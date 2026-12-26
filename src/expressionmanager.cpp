/////////////////////////////////////////////////////////////////////////////
// Name:        expressionmanager.cpp
// Purpose:     Optional facial expression & head-tilt key trigger manager
// Copyright:   (C) 2026 eViacam fork contributors
//
//  This program is free software: you can redistribute it and/or modify
//  it under the terms of the GNU General Public License as published by
//  the Free Software Foundation, either version 3 of the License, or
//  (at your option) any later version.
/////////////////////////////////////////////////////////////////////////////
#include "expressionmanager.h"
#include "sampleutils.h"
#include "timeutil.h"
#include "simplelog.h"

#include <opencv2/calib3d.hpp>
#include <opencv2/core/persistence.hpp>
#include <opencv2/imgproc.hpp>
#include <wx/app.h>
#include <wx/filename.h>
#include <wx/intl.h>
#include <algorithm>
#include <cmath>
#include <fstream>

static const int kNeutralTargetSamples = 6;
static const int kExprTargetSamples = 10;
static const unsigned long kPrepareDelayMs = 1200UL;
static const int kBlendshapeFeatureDim = 55; // 51 ARKit muscles + tilt/yaw/pitch + neutral
static const int kLegacyFeatureDim = 586;    // 24*24 CLAHE patch + 7 FER probs + 3 geom ratios

static float ClampFloat(float v, float lo, float hi)
{
	if (v < lo) return lo;
	if (v > hi) return hi;
	return v;
}

static bool IsValidFeatureDim(int dim)
{
	return dim == kBlendshapeFeatureDim || dim == kLegacyFeatureDim;
}

static void BuildBlendshapeFeature(const float bs[52], float tiltDeg, float yawRatio, float pitchRatio, cv::Mat& out)
{
	out = cv::Mat::zeros(1, kBlendshapeFeatureDim, CV_32F);
	for (int i = 0; i < 51; ++i) {
		out.at<float>(0, i) = ClampFloat(bs[i + 1], 0.0f, 1.0f);
	}
	out.at<float>(0, 51) = ClampFloat(tiltDeg / 30.0f, -1.0f, 1.0f) * 0.40f;
	out.at<float>(0, 52) = ClampFloat(yawRatio, -1.0f, 1.0f) * 0.20f;
	out.at<float>(0, 53) = ClampFloat(pitchRatio, -1.0f, 1.0f) * 0.20f;
	out.at<float>(0, 54) = ClampFloat(bs[0], 0.0f, 1.0f) * 0.20f;
}

static float ScoreBuiltinFromBlendshapes(EExpressionType expr, const float bs[52])
{
	switch (expr) {
	case EXPR_SURPRISED: {
		float jaw = bs[25]; // jawOpen
		float brow = 0.5f * (bs[3] + 0.5f * (bs[4] + bs[5])); // browInnerUp + browOuterUp
		return (std::max)(jaw, brow);
	}
	case EXPR_HAPPY:
		return 0.5f * (bs[44] + bs[45]); // mouthSmileLeft/Right
	case EXPR_ANGRY:
		return 0.5f * (bs[1] + bs[2]);   // browDownLeft/Right
	case EXPR_SAD:
		return 0.7f * 0.5f * (bs[30] + bs[31]) + 0.3f * bs[3]; // mouthFrown + browInnerUp
	case EXPR_FEARFUL:
		return 0.5f * (bs[21] + bs[22]); // eyeWideLeft/Right
	case EXPR_DISGUST:
		return 0.5f * (bs[50] + bs[51]); // noseSneerLeft/Right
	default:
		return 0.0f;
	}
}

static const int kFerIndexForExpr[EXPR_BUILTIN_COUNT] = {
	6,  // EXPR_SURPRISED -> surprised
	3,  // EXPR_HAPPY     -> happy
	0,  // EXPR_ANGRY     -> angry
	5,  // EXPR_SAD       -> sad
	2,  // EXPR_FEARFUL   -> fearful
	1,  // EXPR_DISGUST   -> disgust
	-1, // EXPR_TILT_LEFT
	-1  // EXPR_TILT_RIGHT
};

static const char* kFerNames[7] = {
	"angry", "disgust", "fearful", "happy", "neutral", "sad", "surprised"
};

static bool CheckFerFile(const std::string& path)
{
	if (path.empty()) return false;
	std::ifstream ifs(path.c_str(), std::ios::binary | std::ios::ate);
	if (!ifs.is_open()) return false;
	return ifs.tellg() >= 1000000;
}

static std::vector<KeyboardCode> CollectKeys(const ExpressionRule& r)
{
	std::vector<KeyboardCode> out;
	unsigned int n = r.keyCount;
	if (n > ExpressionRule::MAX_KEYS) n = ExpressionRule::MAX_KEYS;
	for (unsigned int i = 0; i < n; ++i) {
		if (r.keys[i].is_valud())
			out.push_back(r.keys[i]);
	}
	return out;
}

static int ExprTypeFromFerIndex(int ferIdx)
{
	for (int e = 0; e < (int)EXPR_BUILTIN_COUNT; ++e) {
		if (kFerIndexForExpr[e] == ferIdx) return e;
	}
	return -1;
}

static cv::Mat StackRowMats(const std::vector<cv::Mat>& rows)
{
	if (rows.empty()) return cv::Mat();
	int cols = rows[0].cols;
	cv::Mat stacked((int)rows.size(), cols, CV_32F);
	for (size_t i = 0; i < rows.size(); ++i) {
		if (rows[i].rows == 1 && rows[i].cols == cols) {
			cv::Mat r;
			rows[i].convertTo(r, CV_32F);
			r.copyTo(stacked.row((int)i));
		}
	}
	return stacked;
}

static std::vector<cv::Mat> UnstackRowMats(const cv::Mat& stacked)
{
	std::vector<cv::Mat> out;
	if (stacked.empty() || !IsValidFeatureDim(stacked.cols)) return out;
	cv::Mat f;
	stacked.convertTo(f, CV_32F);
	out.reserve((size_t)f.rows);
	for (int i = 0; i < f.rows; ++i) {
		out.push_back(f.row(i).clone());
	}
	return out;
}

static bool ComputeModelFromSamples(const std::vector<cv::Mat>& neutralFeats,
	const std::vector<cv::Mat>& exprFeats,
	cv::Mat& meanNeutralOut, cv::Mat& unitDirOut, float& targetProjOut)
{
	if (neutralFeats.empty() || exprFeats.empty()) return false;
	const int dim = neutralFeats[0].cols;
	if (!IsValidFeatureDim(dim)) return false;

	cv::Mat meanNeutral = cv::Mat::zeros(1, dim, CV_32F);
	size_t nValid = 0;
	for (size_t i = 0; i < neutralFeats.size(); ++i) {
		if (neutralFeats[i].cols == dim) {
			meanNeutral += neutralFeats[i];
			++nValid;
		}
	}
	if (nValid == 0) return false;
	meanNeutral /= (float)nValid;

	cv::Mat meanExpr = cv::Mat::zeros(1, dim, CV_32F);
	size_t eValid = 0;
	for (size_t i = 0; i < exprFeats.size(); ++i) {
		if (exprFeats[i].cols == dim) {
			meanExpr += exprFeats[i];
			++eValid;
		}
	}
	if (eValid == 0) return false;
	meanExpr /= (float)eValid;

	cv::Mat delta = meanExpr - meanNeutral;
	float targetProj = (float)cv::norm(delta);
	const float minProj = (dim == kBlendshapeFeatureDim) ? 0.08f : 0.05f;
	if (targetProj < minProj) return false;

	meanNeutralOut = meanNeutral;
	unitDirOut = delta / targetProj;
	targetProjOut = targetProj;
	return true;
}

CExpressionManager::CExpressionManager()
	: m_hasModel(false)
	, m_enabled(false)
	, m_stopping(false)
	, m_trainActive(false)
	, m_trainCompleted(false)
	, m_trainFailed(false)
	, m_trainFaceVisible(false)
	, m_trainPhase(TRAIN_IDLE)
	, m_trainPhaseStartMs(0)
	, m_liveConfPct(0)
	, m_liveTiltDeg(0.0f)
	, m_liveValid(false)
{
	for (int i = 0; i < (int)EXPR_BUILTIN_COUNT; ++i) {
		m_builtinEnabled[i] = true;
		m_builtinDeleted[i] = false;
	}
}

CExpressionManager::~CExpressionManager()
{
	SetStopping(true);
	ReleaseAll();
}

bool CExpressionManager::InitHardwareEngine(const wxString& cacheDir)
{
	bool ok = m_ovEngine.Initialize(cacheDir);
	wxString preferred;
	{
		wxCriticalSectionLocker lock(m_cs);
		preferred = m_computeDevice;
	}
	if (!preferred.IsEmpty()) {
		m_ovEngine.SetPreferredDevice(preferred);
	}
	else {
		wxCriticalSectionLocker lock(m_cs);
		m_computeDevice = m_ovEngine.GetPreferredDevice();
	}
	return ok;
}

bool CExpressionManager::LoadBlendshapeModels(const std::string& landmarksTflitePath, const std::string& blendshapesTflitePath)
{
	wxString dev;
	{
		wxCriticalSectionLocker lock(m_cs);
		dev = m_computeDevice;
	}
	if (!dev.IsEmpty()) {
		m_ovEngine.SetPreferredDevice(dev);
	}
	return m_ovEngine.LoadBlendshapeModels(landmarksTflitePath, blendshapesTflitePath);
}

wxString CExpressionManager::GetComputeDevice() const
{
	wxCriticalSectionLocker lock(m_cs);
	if (!m_computeDevice.IsEmpty()) return m_computeDevice;
	return m_ovEngine.GetPreferredDevice();
}

bool CExpressionManager::SetComputeDevice(const wxString& deviceId)
{
	{
		wxCriticalSectionLocker lock(m_cs);
		m_computeDevice = deviceId;
	}
	return m_ovEngine.SetPreferredDevice(deviceId);
}

bool CExpressionManager::LoadModel(const std::string& ferPath)
{
	if (!CheckFerFile(ferPath)) return false;

	try {
		cv::dnn::Net net = cv::dnn::readNetFromONNX(ferPath);
		if (net.empty()) return false;
		net.setPreferableBackend(cv::dnn::DNN_BACKEND_OPENCV);
		net.setPreferableTarget(cv::dnn::DNN_TARGET_CPU);

		wxCriticalSectionLocker lock(m_cs);
		m_net = net;
		m_hasModel = true;
		SLOG_INFO("FER expression model loaded: %s", ferPath.c_str());
		return true;
	}
	catch (const cv::Exception& e) {
		SLOG_WARNING("Failed to load FER model (%s): %s", ferPath.c_str(), e.what());
		return false;
	}
	catch (...) {
		SLOG_WARNING("Unknown error loading FER model: %s", ferPath.c_str());
		return false;
	}
}

bool CExpressionManager::GetEnabled() const
{
	wxCriticalSectionLocker lock(m_cs);
	return m_enabled;
}

void CExpressionManager::SetEnabled(bool enabled)
{
	std::vector< std::vector<KeyboardCode> > toRelease;
	{
		wxCriticalSectionLocker lock(m_cs);
		if (m_enabled == enabled) return;
		m_enabled = enabled;
		if (!enabled) {
			m_liveValid = false;
			m_liveLabel.Clear();
			m_liveConfPct = 0;
			m_liveTiltDeg = 0.0f;
			for (size_t i = 0; i < m_rules.size(); ++i) {
				std::vector<KeyboardCode> keys;
				ReleaseRuleLocked(m_rules[i], keys);
				if (!keys.empty()) toRelease.push_back(keys);
			}
		}
	}
	for (size_t i = 0; i < toRelease.size(); ++i) {
		DispatchComboAsync(toRelease[i], false, false);
	}
}

void CExpressionManager::SetStopping(bool stopping)
{
	wxCriticalSectionLocker lock(m_cs);
	m_stopping = stopping;
}

size_t CExpressionManager::GetCount() const
{
	wxCriticalSectionLocker lock(m_cs);
	return m_rules.size();
}

std::vector<ExpressionRule> CExpressionManager::GetRulesCopy() const
{
	wxCriticalSectionLocker lock(m_cs);
	return m_rules;
}

void CExpressionManager::AddRule(const ExpressionRule& rule)
{
	ExpressionRule r = rule;
	if (r.expression < 0 || r.expression > EXPR_CUSTOM) r.expression = EXPR_SURPRISED;
	if (r.expression != EXPR_CUSTOM) r.customName.Clear();
	if (r.keyCount < 1) r.keyCount = 1;
	if (r.keyCount > ExpressionRule::MAX_KEYS) r.keyCount = ExpressionRule::MAX_KEYS;
	if (r.mode < EXPR_MODE_TAP || r.mode > EXPR_MODE_TOGGLE) r.mode = EXPR_MODE_TAP;
	if (r.minConfidencePct < 50) r.minConfidencePct = 50;
	if (r.minConfidencePct > 95) r.minConfidencePct = 95;
	if (r.holdMs < 100) r.holdMs = 100;
	if (r.holdMs > 2000) r.holdMs = 2000;
	if (r.cooldownMs < 200) r.cooldownMs = 200;
	if (r.cooldownMs > 5000) r.cooldownMs = 5000;
	r.active = false;
	r.triggeredThisHold = false;
	r.detectStartMs = 0;
	r.lastTriggerMs = 0;

	wxCriticalSectionLocker lock(m_cs);
	m_rules.push_back(r);
}

void CExpressionManager::RemoveRule(size_t index)
{
	std::vector<KeyboardCode> toRelease;
	{
		wxCriticalSectionLocker lock(m_cs);
		if (index >= m_rules.size()) return;
		ReleaseRuleLocked(m_rules[index], toRelease);
		m_rules.erase(m_rules.begin() + index);
	}
	if (!toRelease.empty())
		DispatchComboAsync(toRelease, false, false);
}

void CExpressionManager::SetRuleExpression(size_t index, EExpressionType expr, const wxString& customName)
{
	std::vector<KeyboardCode> toRelease;
	{
		wxCriticalSectionLocker lock(m_cs);
		if (index >= m_rules.size()) return;
		ReleaseRuleLocked(m_rules[index], toRelease);
		if (expr < 0 || expr > EXPR_CUSTOM) expr = EXPR_SURPRISED;
		m_rules[index].expression = expr;
		if (expr == EXPR_CUSTOM)
			m_rules[index].customName = customName;
		else
			m_rules[index].customName.Clear();
	}
	if (!toRelease.empty())
		DispatchComboAsync(toRelease, false, false);
}

void CExpressionManager::SetRuleKeyCount(size_t index, unsigned int keyCount)
{
	std::vector<KeyboardCode> toRelease;
	{
		wxCriticalSectionLocker lock(m_cs);
		if (index >= m_rules.size()) return;
		ReleaseRuleLocked(m_rules[index], toRelease);
		if (keyCount < 1) keyCount = 1;
		if (keyCount > ExpressionRule::MAX_KEYS) keyCount = ExpressionRule::MAX_KEYS;
		ExpressionRule& r = m_rules[index];
		r.keyCount = keyCount;
		if (keyCount >= 2 && !r.keys[1].is_valud())
			r.keys[1] = KeyboardCode::FromWXK(WXK_SHIFT);
		if (keyCount >= 3 && !r.keys[2].is_valud())
			r.keys[2] = KeyboardCode::FromChar('A');
	}
	if (!toRelease.empty())
		DispatchComboAsync(toRelease, false, false);
}

void CExpressionManager::SetRuleKey(size_t index, unsigned int slot, const KeyboardCode& key)
{
	std::vector<KeyboardCode> toRelease;
	{
		wxCriticalSectionLocker lock(m_cs);
		if (index >= m_rules.size() || slot >= ExpressionRule::MAX_KEYS) return;
		ReleaseRuleLocked(m_rules[index], toRelease);
		m_rules[index].keys[slot] = key;
	}
	if (!toRelease.empty())
		DispatchComboAsync(toRelease, false, false);
}

void CExpressionManager::SetRuleMode(size_t index, EExprActionMode mode)
{
	std::vector<KeyboardCode> toRelease;
	{
		wxCriticalSectionLocker lock(m_cs);
		if (index >= m_rules.size()) return;
		ReleaseRuleLocked(m_rules[index], toRelease);
		if (mode < EXPR_MODE_TAP || mode > EXPR_MODE_TOGGLE) mode = EXPR_MODE_TAP;
		m_rules[index].mode = mode;
	}
	if (!toRelease.empty())
		DispatchComboAsync(toRelease, false, false);
}

void CExpressionManager::SetRuleConfidence(size_t index, unsigned int pct)
{
	wxCriticalSectionLocker lock(m_cs);
	if (index >= m_rules.size()) return;
	if (pct < 50) pct = 50;
	if (pct > 95) pct = 95;
	m_rules[index].minConfidencePct = pct;
}

void CExpressionManager::SetRuleHoldMs(size_t index, unsigned int holdMs)
{
	wxCriticalSectionLocker lock(m_cs);
	if (index >= m_rules.size()) return;
	if (holdMs < 100) holdMs = 100;
	if (holdMs > 2000) holdMs = 2000;
	m_rules[index].holdMs = holdMs;
}

void CExpressionManager::ReleaseRuleLocked(ExpressionRule& rule, std::vector<KeyboardCode>& toRelease)
{
	if (rule.active) {
		toRelease = CollectKeys(rule);
		rule.active = false;
	}
	rule.triggeredThisHold = false;
	rule.detectStartMs = 0;
}

void CExpressionManager::ReleaseAll()
{
	std::vector< std::vector<KeyboardCode> > toRelease;
	{
		wxCriticalSectionLocker lock(m_cs);
		for (size_t i = 0; i < m_rules.size(); ++i) {
			std::vector<KeyboardCode> keys;
			ReleaseRuleLocked(m_rules[i], keys);
			if (!keys.empty()) toRelease.push_back(keys);
		}
	}
	for (size_t i = 0; i < toRelease.size(); ++i) {
		DispatchComboAsync(toRelease[i], false, false);
	}
}

void CExpressionManager::DispatchComboAsync(const std::vector<KeyboardCode>& keys, bool down, bool tap)
{
	if (keys.empty()) return;
	{
		wxCriticalSectionLocker lock(m_cs);
		if (m_stopping) return;
	}
	if (!wxTheApp) return;

	wxTheApp->CallAfter([keys, down, tap]() {
		if (tap) {
			for (size_t i = 0; i < keys.size(); ++i) {
				KeyboardCode k = keys[i];
				k.SendKeyDown();
			}
			for (int i = (int)keys.size() - 1; i >= 0; --i) {
				KeyboardCode k = keys[(size_t)i];
				k.SendKeyUp();
			}
		}
		else if (down) {
			for (size_t i = 0; i < keys.size(); ++i) {
				KeyboardCode k = keys[i];
				k.SendKeyDown();
			}
		}
		else {
			for (int i = (int)keys.size() - 1; i >= 0; --i) {
				KeyboardCode k = keys[(size_t)i];
				k.SendKeyUp();
			}
		}
	});
}

bool CExpressionManager::IsBuiltinEnabled(EExpressionType expr) const
{
	if (expr < 0 || expr >= EXPR_BUILTIN_COUNT) return false;
	wxCriticalSectionLocker lock(m_cs);
	return m_builtinEnabled[expr] && !m_builtinDeleted[expr];
}

bool CExpressionManager::IsBuiltinDeleted(EExpressionType expr) const
{
	if (expr < 0 || expr >= EXPR_BUILTIN_COUNT) return true;
	wxCriticalSectionLocker lock(m_cs);
	return m_builtinDeleted[expr];
}

void CExpressionManager::SetBuiltinEnabled(EExpressionType expr, bool enabled)
{
	if (expr < 0 || expr >= EXPR_BUILTIN_COUNT) return;
	std::vector< std::vector<KeyboardCode> > toRelease;
	{
		wxCriticalSectionLocker lock(m_cs);
		if (m_builtinDeleted[expr]) return;
		m_builtinEnabled[expr] = enabled;
		if (!enabled) {
			for (size_t i = 0; i < m_rules.size(); ++i) {
				if (m_rules[i].expression == expr) {
					std::vector<KeyboardCode> keys;
					ReleaseRuleLocked(m_rules[i], keys);
					if (!keys.empty()) toRelease.push_back(keys);
				}
			}
		}
		SaveCustomExpressionsLocked();
	}
	for (size_t i = 0; i < toRelease.size(); ++i) {
		DispatchComboAsync(toRelease[i], false, false);
	}
}

void CExpressionManager::DeleteBuiltinExpression(EExpressionType expr)
{
	if (expr < 0 || expr >= EXPR_BUILTIN_COUNT) return;
	std::vector< std::vector<KeyboardCode> > toRelease;
	{
		wxCriticalSectionLocker lock(m_cs);
		m_builtinDeleted[expr] = true;
		m_builtinEnabled[expr] = false;
		for (size_t i = 0; i < m_rules.size(); ++i) {
			if (m_rules[i].expression == expr) {
				std::vector<KeyboardCode> keys;
				ReleaseRuleLocked(m_rules[i], keys);
				if (!keys.empty()) toRelease.push_back(keys);
			}
		}
		SaveCustomExpressionsLocked();
	}
	for (size_t i = 0; i < toRelease.size(); ++i) {
		DispatchComboAsync(toRelease[i], false, false);
	}
}

void CExpressionManager::RestoreBuiltinExpressions()
{
	wxCriticalSectionLocker lock(m_cs);
	for (int i = 0; i < (int)EXPR_BUILTIN_COUNT; ++i) {
		m_builtinDeleted[i] = false;
		m_builtinEnabled[i] = true;
	}
	SaveCustomExpressionsLocked();
}

bool CExpressionManager::HasDeletedBuiltins() const
{
	wxCriticalSectionLocker lock(m_cs);
	for (int i = 0; i < (int)EXPR_BUILTIN_COUNT; ++i) {
		if (m_builtinDeleted[i]) return true;
	}
	return false;
}

void CExpressionManager::SetCustomStoragePath(const std::string& path)
{
	wxCriticalSectionLocker lock(m_cs);
	m_customStoragePath = path;
}

void CExpressionManager::SetCustomSamplesBaseDir(const wxString& baseDir)
{
	wxCriticalSectionLocker lock(m_cs);
	m_customSamplesBaseDir = baseDir;
}

wxString CExpressionManager::GetCustomSampleThumbPath(const wxString& name, bool isNeutral, size_t index) const
{
	wxString baseDir;
	{
		wxCriticalSectionLocker lock(m_cs);
		baseDir = m_customSamplesBaseDir;
	}
	if (baseDir.IsEmpty() || name.IsEmpty()) return wxString();
	wxString sub = sampleutils::MakeSafeExprDirName(name);
	wxString sep = wxFileName::GetPathSeparator();
	wxString fileName = wxString::Format(isNeutral ? _T("neutral_%02lu.png") : _T("expr_%02lu.png"), (unsigned long)index);
	return baseDir + sep + sub + sep + fileName;
}

bool CExpressionManager::LoadCustomExpressions(const std::string& path)
{
	{
		wxCriticalSectionLocker lock(m_cs);
		m_customStoragePath = path;
	}
	if (path.empty()) return false;

	std::ifstream test(path.c_str(), std::ios::binary);
	if (!test.is_open()) return false;
	test.close();

	try {
		cv::FileStorage fs(path, cv::FileStorage::READ);
		if (!fs.isOpened()) return false;

		bool bEnabled[EXPR_BUILTIN_COUNT];
		bool bDeleted[EXPR_BUILTIN_COUNT];
		for (int i = 0; i < (int)EXPR_BUILTIN_COUNT; ++i) {
			bEnabled[i] = true;
			bDeleted[i] = false;
		}
		cv::FileNode bEnNode = fs["builtinEnabled"];
		if (bEnNode.type() == cv::FileNode::SEQ) {
			int idx = 0;
			for (cv::FileNodeIterator it = bEnNode.begin(); it != bEnNode.end() && idx < (int)EXPR_BUILTIN_COUNT; ++it, ++idx) {
				bEnabled[idx] = ((int)(*it) != 0);
			}
		}
		cv::FileNode bDelNode = fs["builtinDeleted"];
		if (bDelNode.type() == cv::FileNode::SEQ) {
			int idx = 0;
			for (cv::FileNodeIterator it = bDelNode.begin(); it != bDelNode.end() && idx < (int)EXPR_BUILTIN_COUNT; ++it, ++idx) {
				bDeleted[idx] = ((int)(*it) != 0);
			}
		}

		std::vector<CustomExpression> loaded;
		cv::FileNode listNode = fs["expressions"];
		if (listNode.type() == cv::FileNode::SEQ) {
			for (cv::FileNodeIterator it = listNode.begin(); it != listNode.end(); ++it) {
				std::string nameUtf8;
				cv::Mat meanNeutral, unitDir, neutralStacked, exprStacked;
				float targetProj = 0.0f;
				int enabledVal = 1;
				(*it)["name"] >> nameUtf8;
				(*it)["meanNeutral"] >> meanNeutral;
				(*it)["unitDir"] >> unitDir;
				(*it)["targetProj"] >> targetProj;
				if (!(*it)["enabled"].empty())
					(*it)["enabled"] >> enabledVal;
				if (!(*it)["neutralSamples"].empty())
					(*it)["neutralSamples"] >> neutralStacked;
				if (!(*it)["exprSamples"].empty())
					(*it)["exprSamples"] >> exprStacked;

				if (nameUtf8.empty() || meanNeutral.empty() || unitDir.empty() ||
					!IsValidFeatureDim(meanNeutral.cols) || unitDir.cols != meanNeutral.cols ||
					meanNeutral.rows != 1 || unitDir.rows != 1 ||
					targetProj <= 1e-5f) {
					continue;
				}

				CustomExpression ce;
				ce.name = wxString::FromUTF8(nameUtf8.c_str());
				meanNeutral.convertTo(ce.meanNeutral, CV_32F);
				unitDir.convertTo(ce.unitDir, CV_32F);
				ce.targetProj = targetProj;
				ce.enabled = (enabledVal != 0);
				ce.neutralSamples = UnstackRowMats(neutralStacked);
				ce.exprSamples = UnstackRowMats(exprStacked);
				loaded.push_back(ce);
			}
		}

		wxCriticalSectionLocker lock(m_cs);
		for (int i = 0; i < (int)EXPR_BUILTIN_COUNT; ++i) {
			m_builtinEnabled[i] = bEnabled[i];
			m_builtinDeleted[i] = bDeleted[i];
		}
		m_customExpressions = loaded;
		SLOG_INFO("Loaded %lu custom expressions from %s", (unsigned long)loaded.size(), path.c_str());
		return true;
	}
	catch (const cv::Exception& e) {
		SLOG_WARNING("Failed to load custom expressions (%s): %s", path.c_str(), e.what());
		return false;
	}
}

bool CExpressionManager::SaveCustomExpressionsLocked() const
{
	if (m_customStoragePath.empty()) return false;
	try {
		wxString wpath = wxString::FromUTF8(m_customStoragePath.c_str());
		wxFileName fn(wpath);
		wxString dir = fn.GetPath();
		if (!dir.IsEmpty() && !wxDirExists(dir)) {
			wxFileName::Mkdir(dir, wxS_DIR_DEFAULT, wxPATH_MKDIR_FULL);
		}

		cv::FileStorage fs(m_customStoragePath, cv::FileStorage::WRITE);
		if (!fs.isOpened()) return false;

		fs << "builtinEnabled" << "[";
		for (int i = 0; i < (int)EXPR_BUILTIN_COUNT; ++i) {
			fs << (m_builtinEnabled[i] ? 1 : 0);
		}
		fs << "]";

		fs << "builtinDeleted" << "[";
		for (int i = 0; i < (int)EXPR_BUILTIN_COUNT; ++i) {
			fs << (m_builtinDeleted[i] ? 1 : 0);
		}
		fs << "]";

		fs << "expressions" << "[";
		for (size_t i = 0; i < m_customExpressions.size(); ++i) {
			const CustomExpression& ce = m_customExpressions[i];
			std::string nameUtf8(ce.name.mb_str(wxConvUTF8));
			fs << "{";
			fs << "name" << nameUtf8;
			fs << "enabled" << (ce.enabled ? 1 : 0);
			fs << "meanNeutral" << ce.meanNeutral;
			fs << "unitDir" << ce.unitDir;
			fs << "targetProj" << ce.targetProj;
			if (!ce.neutralSamples.empty())
				fs << "neutralSamples" << StackRowMats(ce.neutralSamples);
			if (!ce.exprSamples.empty())
				fs << "exprSamples" << StackRowMats(ce.exprSamples);
			fs << "}";
		}
		fs << "]";
		fs.release();
		return true;
	}
	catch (const cv::Exception& e) {
		SLOG_WARNING("Failed to save custom expressions (%s): %s", m_customStoragePath.c_str(), e.what());
		return false;
	}
}

bool CExpressionManager::SaveCustomExpressions() const
{
	wxCriticalSectionLocker lock(m_cs);
	return SaveCustomExpressionsLocked();
}

std::vector<wxString> CExpressionManager::GetCustomExpressionNames() const
{
	wxCriticalSectionLocker lock(m_cs);
	std::vector<wxString> names;
	names.reserve(m_customExpressions.size());
	for (size_t i = 0; i < m_customExpressions.size(); ++i) {
		names.push_back(m_customExpressions[i].name);
	}
	return names;
}

bool CExpressionManager::IsCustomEnabled(const wxString& name) const
{
	wxCriticalSectionLocker lock(m_cs);
	for (size_t i = 0; i < m_customExpressions.size(); ++i) {
		if (m_customExpressions[i].name.CmpNoCase(name) == 0) {
			return m_customExpressions[i].enabled;
		}
	}
	return false;
}

void CExpressionManager::SetCustomEnabled(const wxString& name, bool enabled)
{
	std::vector< std::vector<KeyboardCode> > toRelease;
	{
		wxCriticalSectionLocker lock(m_cs);
		for (size_t i = 0; i < m_customExpressions.size(); ++i) {
			if (m_customExpressions[i].name.CmpNoCase(name) == 0) {
				m_customExpressions[i].enabled = enabled;
				if (!enabled) {
					for (size_t r = 0; r < m_rules.size(); ++r) {
						if (m_rules[r].expression == EXPR_CUSTOM && m_rules[r].customName.CmpNoCase(name) == 0) {
							std::vector<KeyboardCode> keys;
							ReleaseRuleLocked(m_rules[r], keys);
							if (!keys.empty()) toRelease.push_back(keys);
						}
					}
				}
				SaveCustomExpressionsLocked();
				break;
			}
		}
	}
	for (size_t i = 0; i < toRelease.size(); ++i) {
		DispatchComboAsync(toRelease[i], false, false);
	}
}

bool CExpressionManager::GetCustomSampleCounts(const wxString& name, int& neutralCountOut, int& exprCountOut) const
{
	neutralCountOut = 0;
	exprCountOut = 0;
	wxCriticalSectionLocker lock(m_cs);
	for (size_t i = 0; i < m_customExpressions.size(); ++i) {
		if (m_customExpressions[i].name.CmpNoCase(name) == 0) {
			neutralCountOut = (int)m_customExpressions[i].neutralSamples.size();
			exprCountOut = (int)m_customExpressions[i].exprSamples.size();
			return true;
		}
	}
	return false;
}

bool CExpressionManager::ExtractFeatureFromFrame(const cv::Mat& bgrImage, const DetectedFace& face, cv::Mat& featOut)
{
	float probs[7] = { 0.0f };
	bool ferValid = false;
	float tiltDeg = 0.0f;
	return ExtractFeatureVector(bgrImage, face, featOut, probs, ferValid, tiltDeg);
}

bool CExpressionManager::CommitCustomExpressionSamples(const wxString& name,
	const std::vector<cv::Mat>& neutralFeats, const std::vector<cv::Mat>& neutralThumbs,
	const std::vector<cv::Mat>& exprFeats, const std::vector<cv::Mat>& exprThumbs)
{
	wxString trimmed = name;
	trimmed.Trim(true).Trim(false);
	if (trimmed.IsEmpty() || neutralFeats.empty() || exprFeats.empty()) return false;

	cv::Mat meanNeutral, unitDir;
	float targetProj = 0.0f;
	if (!ComputeModelFromSamples(neutralFeats, exprFeats, meanNeutral, unitDir, targetProj))
		return false;

	wxString sampleDir;
	{
		wxCriticalSectionLocker lock(m_cs);
		CustomExpression ce;
		ce.name = trimmed;
		ce.meanNeutral = meanNeutral;
		ce.unitDir = unitDir;
		ce.targetProj = targetProj;
		ce.enabled = true;
		for (size_t i = 0; i < neutralFeats.size(); ++i) ce.neutralSamples.push_back(neutralFeats[i].clone());
		for (size_t i = 0; i < exprFeats.size(); ++i) ce.exprSamples.push_back(exprFeats[i].clone());

		bool replaced = false;
		for (size_t i = 0; i < m_customExpressions.size(); ++i) {
			if (m_customExpressions[i].name.CmpNoCase(ce.name) == 0) {
				m_customExpressions[i] = ce;
				replaced = true;
				break;
			}
		}
		if (!replaced) {
			m_customExpressions.push_back(ce);
		}
		SaveCustomExpressionsLocked();
		if (!m_customSamplesBaseDir.IsEmpty()) {
			sampleDir = m_customSamplesBaseDir + wxFileName::GetPathSeparator() + sampleutils::MakeSafeExprDirName(trimmed);
		}
	}

	if (!sampleDir.IsEmpty()) {
		sampleutils::DeleteAllPngsInDir(sampleDir);
		for (size_t i = 0; i < neutralThumbs.size(); ++i) {
			if (!neutralThumbs[i].empty()) {
				sampleutils::SaveBgrMatPng(neutralThumbs[i], GetCustomSampleThumbPath(trimmed, true, i));
			}
		}
		for (size_t i = 0; i < exprThumbs.size(); ++i) {
			if (!exprThumbs[i].empty()) {
				sampleutils::SaveBgrMatPng(exprThumbs[i], GetCustomSampleThumbPath(trimmed, false, i));
			}
		}
	}
	return true;
}

bool CExpressionManager::ReplaceCustomExpressionSamples(const wxString& name,
	const std::vector<size_t>& neutralIndices,
	const std::vector<cv::Mat>& newNeutralFeats,
	const std::vector<cv::Mat>& newNeutralThumbs,
	const std::vector<size_t>& exprIndices,
	const std::vector<cv::Mat>& newExprFeats,
	const std::vector<cv::Mat>& newExprThumbs)
{
	if (neutralIndices.size() != newNeutralFeats.size() || exprIndices.size() != newExprFeats.size())
		return false;

	bool ok = false;
	{
		wxCriticalSectionLocker lock(m_cs);
		for (size_t i = 0; i < m_customExpressions.size(); ++i) {
			if (m_customExpressions[i].name.CmpNoCase(name) != 0) continue;

			std::vector<cv::Mat> nCopy = m_customExpressions[i].neutralSamples;
			std::vector<cv::Mat> eCopy = m_customExpressions[i].exprSamples;
			for (size_t k = 0; k < neutralIndices.size(); ++k) {
				if (neutralIndices[k] < nCopy.size() && !newNeutralFeats[k].empty()) {
					nCopy[neutralIndices[k]] = newNeutralFeats[k].clone();
				}
			}
			for (size_t k = 0; k < exprIndices.size(); ++k) {
				if (exprIndices[k] < eCopy.size() && !newExprFeats[k].empty()) {
					eCopy[exprIndices[k]] = newExprFeats[k].clone();
				}
			}

			cv::Mat meanNeutral, unitDir;
			float targetProj = 0.0f;
			if (!ComputeModelFromSamples(nCopy, eCopy, meanNeutral, unitDir, targetProj))
				return false;

			m_customExpressions[i].neutralSamples = nCopy;
			m_customExpressions[i].exprSamples = eCopy;
			m_customExpressions[i].meanNeutral = meanNeutral;
			m_customExpressions[i].unitDir = unitDir;
			m_customExpressions[i].targetProj = targetProj;
			SaveCustomExpressionsLocked();
			ok = true;
			break;
		}
	}

	if (ok) {
		for (size_t k = 0; k < neutralIndices.size() && k < newNeutralThumbs.size(); ++k) {
			if (!newNeutralThumbs[k].empty()) {
				sampleutils::SaveBgrMatPng(newNeutralThumbs[k], GetCustomSampleThumbPath(name, true, neutralIndices[k]));
			}
		}
		for (size_t k = 0; k < exprIndices.size() && k < newExprThumbs.size(); ++k) {
			if (!newExprThumbs[k].empty()) {
				sampleutils::SaveBgrMatPng(newExprThumbs[k], GetCustomSampleThumbPath(name, false, exprIndices[k]));
			}
		}
	}
	return ok;
}

bool CExpressionManager::DeleteCustomExpression(const wxString& name)
{
	std::vector< std::vector<KeyboardCode> > toRelease;
	bool removed = false;
	wxString sampleDir;
	{
		wxCriticalSectionLocker lock(m_cs);
		for (size_t i = 0; i < m_customExpressions.size(); ++i) {
			if (m_customExpressions[i].name.CmpNoCase(name) == 0) {
				m_customExpressions.erase(m_customExpressions.begin() + i);
				removed = true;
				break;
			}
		}
		if (removed) {
			for (size_t i = 0; i < m_rules.size(); ++i) {
				if (m_rules[i].expression == EXPR_CUSTOM && m_rules[i].customName.CmpNoCase(name) == 0) {
					std::vector<KeyboardCode> keys;
					ReleaseRuleLocked(m_rules[i], keys);
					if (!keys.empty()) toRelease.push_back(keys);
				}
			}
			SaveCustomExpressionsLocked();
			if (!m_customSamplesBaseDir.IsEmpty()) {
				sampleDir = m_customSamplesBaseDir + wxFileName::GetPathSeparator() + sampleutils::MakeSafeExprDirName(name);
			}
		}
	}
	if (!sampleDir.IsEmpty()) {
		sampleutils::DeleteAllPngsInDir(sampleDir);
	}
	for (size_t i = 0; i < toRelease.size(); ++i) {
		DispatchComboAsync(toRelease[i], false, false);
	}
	return removed;
}

bool CExpressionManager::StartCustomTraining(const wxString& name)
{
	wxString trimmed = name;
	trimmed.Trim(true).Trim(false);
	if (trimmed.IsEmpty()) return false;

	wxCriticalSectionLocker lock(m_cs);
	m_trainNeutralSamples.clear();
	m_trainExprSamples.clear();
	m_trainName = trimmed;
	m_trainPhase = TRAIN_NEUTRAL;
	m_trainPhaseStartMs = CTimeUtil::GetMiliCount();
	m_trainActive = true;
	m_trainCompleted = false;
	m_trainFailed = false;
	m_trainFaceVisible = false;
	return true;
}

void CExpressionManager::CancelCustomTraining()
{
	wxCriticalSectionLocker lock(m_cs);
	m_trainActive = false;
	m_trainCompleted = false;
	m_trainFailed = false;
	m_trainFaceVisible = false;
	m_trainPhase = TRAIN_IDLE;
	m_trainNeutralSamples.clear();
	m_trainExprSamples.clear();
}

bool CExpressionManager::IsCustomTrainingActive() const
{
	wxCriticalSectionLocker lock(m_cs);
	return m_trainActive;
}

void CExpressionManager::GetCustomTrainingStatus(bool& active, EExprTrainPhase& phase, int& progressPct,
	bool& completed, bool& failed, bool& faceVisible, wxString& nameOut) const
{
	wxCriticalSectionLocker lock(m_cs);
	active = m_trainActive;
	phase = m_trainPhase;
	completed = m_trainCompleted;
	failed = m_trainFailed;
	faceVisible = m_trainFaceVisible;
	nameOut = m_trainName;

	if (completed) {
		progressPct = 100;
	}
	else if (m_trainPhase == TRAIN_NEUTRAL) {
		progressPct = (int)((m_trainNeutralSamples.size() * 40) / kNeutralTargetSamples);
	}
	else if (m_trainPhase == TRAIN_PREPARE) {
		progressPct = 40;
	}
	else if (m_trainPhase == TRAIN_EXPRESSION) {
		progressPct = 40 + (int)((m_trainExprSamples.size() * 60) / kExprTargetSamples);
	}
	else {
		progressPct = 0;
	}
	if (progressPct < 0) progressPct = 0;
	if (progressPct > 100) progressPct = 100;
}

void CExpressionManager::NotifyNoFaceDuringTraining()
{
	wxCriticalSectionLocker lock(m_cs);
	m_trainFaceVisible = false;
}

bool CExpressionManager::ExtractFeatureVector(const cv::Mat& bgrImage, const DetectedFace& face,
	cv::Mat& featOut, float probsOut[7], bool& ferValidOut, float& tiltDegOut)
{
	ferValidOut = false;
	for (int i = 0; i < 7; ++i) probsOut[i] = 0.0f;

	if (!face.hasLandmarks || bgrImage.empty() || bgrImage.channels() != 3)
		return false;

	// Primary high-precision path: OpenVINO + MediaPipe 52 ARKit Blendshapes
	if (m_ovEngine.IsReady()) {
		float bs[52] = { 0.0f };
		float yawRatio = 0.0f;
		float pitchRatio = 0.0f;
		if (m_ovEngine.RunBlendshapes(bgrImage, face, bs, tiltDegOut, yawRatio, pitchRatio)) {
			BuildBlendshapeFeature(bs, tiltDegOut, yawRatio, pitchRatio, featOut);
			return true;
		}
	}

	const double pi = 3.14159265358979323846;
	tiltDegOut = (float)(std::atan2(
		face.leftEye.y - face.rightEye.y,
		face.leftEye.x - face.rightEye.x) * (180.0 / pi));

	bool hasModel = false;
	bool stopping = false;
	{
		wxCriticalSectionLocker lock(m_cs);
		hasModel = m_hasModel;
		stopping = m_stopping;
	}
	if (stopping) return false;

	try {
		static const float kStdPts[5][2] = {
			{ 38.2946f, 51.6963f },
			{ 73.5318f, 51.5014f },
			{ 56.0252f, 71.7366f },
			{ 41.5493f, 92.3655f },
			{ 70.7299f, 92.2041f }
		};
		cv::Mat srcPts(5, 2, CV_32F);
		srcPts.at<float>(0, 0) = face.rightEye.x;   srcPts.at<float>(0, 1) = face.rightEye.y;
		srcPts.at<float>(1, 0) = face.leftEye.x;    srcPts.at<float>(1, 1) = face.leftEye.y;
		srcPts.at<float>(2, 0) = face.noseTip.x;    srcPts.at<float>(2, 1) = face.noseTip.y;
		srcPts.at<float>(3, 0) = face.rightMouth.x; srcPts.at<float>(3, 1) = face.rightMouth.y;
		srcPts.at<float>(4, 0) = face.leftMouth.x;  srcPts.at<float>(4, 1) = face.leftMouth.y;

		cv::Mat dstPts(5, 2, CV_32F, const_cast<float*>(&kStdPts[0][0]));
		cv::Mat trans = cv::estimateAffine2D(srcPts, dstPts);
		if (trans.empty()) return false;

		cv::Mat alignedBgr;
		cv::warpAffine(bgrImage, alignedBgr, trans, cv::Size(112, 112));

		if (hasModel) {
			cv::Mat alignedFer;
			alignedBgr.convertTo(alignedFer, CV_32F, 1.0 / 255.0);
			alignedFer -= cv::Scalar(0.5, 0.5, 0.5);
			alignedFer /= cv::Scalar(0.5, 0.5, 0.5);

			cv::Mat blob = cv::dnn::blobFromImage(alignedFer);
			cv::Mat out;
			{
				wxCriticalSectionLocker lock(m_cs);
				if (m_hasModel && !m_stopping) {
					m_net.setInput(blob, "data");
					out = m_net.forward("label").clone();
				}
			}

			if (!out.empty() && out.total() >= 7) {
				float logits[7];
				float maxLogit = -1e9f;
				for (int i = 0; i < 7; ++i) {
					logits[i] = out.at<float>(0, i);
					if (logits[i] > maxLogit) maxLogit = logits[i];
				}
				float sumExp = 0.0f;
				for (int i = 0; i < 7; ++i) {
					probsOut[i] = std::exp(logits[i] - maxLogit);
					sumExp += probsOut[i];
				}
				if (sumExp > 1e-6f) {
					for (int i = 0; i < 7; ++i) probsOut[i] /= sumExp;
					ferValidOut = true;
				}
			}
		}

		// Build 586-float normalized feature vector
		cv::Mat gray, grayEq, smallPatch;
		cv::cvtColor(alignedBgr, gray, cv::COLOR_BGR2GRAY);
		cv::Ptr<cv::CLAHE> clahe = cv::createCLAHE(2.0, cv::Size(4, 4));
		clahe->apply(gray, grayEq);
		cv::resize(grayEq, smallPatch, cv::Size(24, 24), 0, 0, cv::INTER_AREA);

		cv::Mat patchF;
		smallPatch.convertTo(patchF, CV_32F);
		patchF = patchF.reshape(1, 1); // 1x576
		cv::Scalar meanVal = cv::mean(patchF);
		patchF -= meanVal[0];
		double pNorm = cv::norm(patchF);
		if (pNorm > 1e-5) {
			patchF /= pNorm;
		}

		featOut = cv::Mat::zeros(1, kLegacyFeatureDim, CV_32F);
		patchF.copyTo(featOut(cv::Rect(0, 0, 576, 1)));

		for (int i = 0; i < 7; ++i) {
			featOut.at<float>(0, 576 + i) = ferValidOut ? (probsOut[i] * 0.5f) : 0.0f;
		}

		float eyeDist = (float)std::hypot(face.leftEye.x - face.rightEye.x, face.leftEye.y - face.rightEye.y);
		if (eyeDist < 5.0f) eyeDist = 5.0f;
		float mouthWidth = (float)std::hypot(face.leftMouth.x - face.rightMouth.x, face.leftMouth.y - face.rightMouth.y);
		float mouthCenterY = 0.5f * (face.leftMouth.y + face.rightMouth.y);
		float tiltNorm = tiltDegOut / 30.0f;
		if (tiltNorm < -1.0f) tiltNorm = -1.0f;
		if (tiltNorm > 1.0f) tiltNorm = 1.0f;

		featOut.at<float>(0, 583) = (mouthWidth / eyeDist) * 0.35f;
		featOut.at<float>(0, 584) = ((mouthCenterY - face.noseTip.y) / eyeDist) * 0.35f;
		featOut.at<float>(0, 585) = tiltNorm * 0.35f;
		return true;
	}
	catch (const cv::Exception& e) {
		SLOG_WARNING("Expression feature extraction error: %s", e.what());
		return false;
	}
}

void CExpressionManager::ProcessTrainingFrame(const cv::Mat& bgrImage, const DetectedFace& face)
{
	if (!IsCustomTrainingActive()) return;

	cv::Mat feat;
	float probs[7] = { 0.0f };
	bool ferValid = false;
	float tiltDeg = 0.0f;
	if (!ExtractFeatureVector(bgrImage, face, feat, probs, ferValid, tiltDeg)) {
		NotifyNoFaceDuringTraining();
		return;
	}

	const unsigned long nowMs = CTimeUtil::GetMiliCount();
	{
		wxCriticalSectionLocker lock(m_cs);
		if (!m_trainActive) return;
		m_trainFaceVisible = true;

		if (m_trainPhase == TRAIN_NEUTRAL) {
			m_trainNeutralSamples.push_back(feat);
			if ((int)m_trainNeutralSamples.size() >= kNeutralTargetSamples) {
				m_trainPhase = TRAIN_PREPARE;
				m_trainPhaseStartMs = nowMs;
			}
		}
		else if (m_trainPhase == TRAIN_PREPARE) {
			if (nowMs >= m_trainPhaseStartMs && (nowMs - m_trainPhaseStartMs) >= kPrepareDelayMs) {
				m_trainPhase = TRAIN_EXPRESSION;
				m_trainPhaseStartMs = nowMs;
			}
		}
		else if (m_trainPhase == TRAIN_EXPRESSION) {
			m_trainExprSamples.push_back(feat);
			if ((int)m_trainExprSamples.size() >= kExprTargetSamples) {
				cv::Mat meanNeutral, unitDir;
				float targetProj = 0.0f;
				if (!ComputeModelFromSamples(m_trainNeutralSamples, m_trainExprSamples, meanNeutral, unitDir, targetProj)) {
					m_trainFailed = true;
					m_trainActive = false;
					m_trainPhase = TRAIN_IDLE;
				}
				else {
					CustomExpression ce;
					ce.name = m_trainName;
					ce.meanNeutral = meanNeutral;
					ce.unitDir = unitDir;
					ce.targetProj = targetProj;

					bool replaced = false;
					for (size_t i = 0; i < m_customExpressions.size(); ++i) {
						if (m_customExpressions[i].name.CmpNoCase(ce.name) == 0) {
							m_customExpressions[i] = ce;
							replaced = true;
							break;
						}
					}
					if (!replaced) {
						m_customExpressions.push_back(ce);
					}

					SaveCustomExpressionsLocked();
					m_trainCompleted = true;
					m_trainActive = false;
					m_trainPhase = TRAIN_IDLE;
				}
				m_trainNeutralSamples.clear();
				m_trainExprSamples.clear();
			}
		}
	}
}

void CExpressionManager::ProcessFace(const cv::Mat& bgrImage, const DetectedFace& face)
{
	bool enabled = false;
	bool stopping = false;
	{
		wxCriticalSectionLocker lock(m_cs);
		enabled = m_enabled;
		stopping = m_stopping;
	}
	if (!enabled || stopping) return;
	if (!face.hasLandmarks || bgrImage.empty() || bgrImage.channels() != 3) return;

	cv::Mat feat;
	float probs[7] = { 0.0f };
	float bs[52] = { 0.0f };
	bool useBlendshapes = false;
	bool ferValid = false;
	float tiltDeg = 0.0f;

	if (m_ovEngine.IsReady()) {
		float yawRatio = 0.0f, pitchRatio = 0.0f;
		if (m_ovEngine.RunBlendshapes(bgrImage, face, bs, tiltDeg, yawRatio, pitchRatio)) {
			BuildBlendshapeFeature(bs, tiltDeg, yawRatio, pitchRatio, feat);
			useBlendshapes = true;
		}
	}
	if (!useBlendshapes) {
		if (!ExtractFeatureVector(bgrImage, face, feat, probs, ferValid, tiltDeg))
			return;
	}

	const unsigned long nowMs = CTimeUtil::GetMiliCount();
	struct PendingAction {
		std::vector<KeyboardCode> keys;
		bool down;
		bool tap;
	};
	std::vector<PendingAction> actions;

	{
		wxCriticalSectionLocker lock(m_cs);

		// Score all enabled custom expressions matching current feature dimension
		std::vector<float> customScores(m_customExpressions.size(), 0.0f);
		wxString bestCustomName;
		float bestCustomScore = 0.0f;
		const float minCos = useBlendshapes ? 0.40f : 0.35f;
		const float baseWeight = useBlendshapes ? 0.35f : 0.40f;
		for (size_t c = 0; c < m_customExpressions.size(); ++c) {
			const CustomExpression& ce = m_customExpressions[c];
			if (!ce.enabled) continue;
			if (ce.targetProj <= 1e-5f || ce.meanNeutral.cols != feat.cols || ce.unitDir.cols != feat.cols)
				continue;
			cv::Mat diff = feat - ce.meanNeutral;
			float diffNorm = (float)cv::norm(diff);
			float proj = (float)diff.dot(ce.unitDir);
			float cosSim = (diffNorm > 1e-5f) ? (proj / diffNorm) : 0.0f;
			float ratio = proj / ce.targetProj;
			float score = 0.0f;
			if (proj > 0.0f && cosSim >= minCos) {
				score = ratio * (baseWeight + (1.0f - baseWeight) * cosSim);
				score = ClampFloat(score, 0.0f, 1.0f);
			}
			customScores[c] = score;
			if (score > bestCustomScore) {
				bestCustomScore = score;
				bestCustomName = ce.name;
			}
		}

		// Determine best active built-in expression (skipping disabled/deleted ones)
		wxString bestBuiltinLabel;
		float bestBuiltinScore = 0.0f;
		if (useBlendshapes) {
			for (int e = 0; e < (int)EXPR_TILT_LEFT; ++e) {
				if (m_builtinDeleted[e] || !m_builtinEnabled[e]) continue;
				float s = ScoreBuiltinFromBlendshapes((EExpressionType)e, bs);
				if (s > bestBuiltinScore) {
					bestBuiltinScore = s;
					bestBuiltinLabel = GetExpressionName((EExpressionType)e);
				}
			}
		}
		else if (ferValid) {
			for (int fi = 0; fi < 7; ++fi) {
				int exprType = ExprTypeFromFerIndex(fi);
				if (exprType >= 0 && (m_builtinDeleted[exprType] || !m_builtinEnabled[exprType]))
					continue;
				if (fi == 4) continue; // neutral
				if (probs[fi] > bestBuiltinScore) {
					bestBuiltinScore = probs[fi];
					bestBuiltinLabel = wxString::FromUTF8(kFerNames[fi]);
				}
			}
		}

		m_liveValid = true;
		m_liveTiltDeg = tiltDeg;
		if (bestCustomScore >= 0.45f && bestCustomScore >= bestBuiltinScore) {
			m_liveLabel = bestCustomName;
			m_liveConfPct = (int)(bestCustomScore * 100.0f + 0.5f);
		}
		else if (bestBuiltinScore >= 0.20f && !bestBuiltinLabel.IsEmpty()) {
			m_liveLabel = bestBuiltinLabel;
			m_liveConfPct = (int)(bestBuiltinScore * 100.0f + 0.5f);
		}
		else {
			m_liveLabel = _T("-");
			m_liveConfPct = 0;
		}

		for (size_t i = 0; i < m_rules.size(); ++i) {
			ExpressionRule& r = m_rules[i];
			bool detected = false;

			if (r.expression == EXPR_CUSTOM) {
				float thresh = (float)r.minConfidencePct / 100.0f;
				for (size_t c = 0; c < m_customExpressions.size(); ++c) {
					if (m_customExpressions[c].enabled && m_customExpressions[c].name.CmpNoCase(r.customName) == 0) {
						detected = (customScores[c] >= thresh);
						break;
					}
				}
			}
			else if (r.expression >= 0 && r.expression < EXPR_BUILTIN_COUNT &&
				(!m_builtinEnabled[r.expression] || m_builtinDeleted[r.expression])) {
				detected = false;
			}
			else if (r.expression == EXPR_TILT_LEFT) {
				float minDeg = 10.0f + ((float)r.minConfidencePct - 50.0f) * 0.25f;
				detected = (tiltDeg >= minDeg);
			}
			else if (r.expression == EXPR_TILT_RIGHT) {
				float minDeg = 10.0f + ((float)r.minConfidencePct - 50.0f) * 0.25f;
				detected = (tiltDeg <= -minDeg);
			}
			else if (useBlendshapes) {
				float thresh = (float)r.minConfidencePct / 100.0f;
				detected = (ScoreBuiltinFromBlendshapes(r.expression, bs) >= thresh);
			}
			else if (ferValid) {
				int ferIdx = kFerIndexForExpr[r.expression];
				if (ferIdx >= 0 && ferIdx < 7) {
					float thresh = (float)r.minConfidencePct / 100.0f;
					detected = (probs[ferIdx] >= thresh);
				}
			}

			if (detected) {
				if (r.detectStartMs == 0) {
					r.detectStartMs = nowMs;
				}
				unsigned long heldMs = (nowMs >= r.detectStartMs) ? (nowMs - r.detectStartMs) : 0UL;
				unsigned long sinceLast = (r.lastTriggerMs == 0) ? 99999UL :
					((nowMs >= r.lastTriggerMs) ? (nowMs - r.lastTriggerMs) : 0UL);

				if (heldMs >= r.holdMs && !r.triggeredThisHold && sinceLast >= r.cooldownMs) {
					std::vector<KeyboardCode> keys = CollectKeys(r);
					r.triggeredThisHold = true;
					r.lastTriggerMs = nowMs;

					if (!keys.empty()) {
						PendingAction act;
						act.keys = keys;
						if (r.mode == EXPR_MODE_TAP) {
							act.down = false;
							act.tap = true;
							actions.push_back(act);
						}
						else if (r.mode == EXPR_MODE_HOLD) {
							if (!r.active) {
								r.active = true;
								act.down = true;
								act.tap = false;
								actions.push_back(act);
							}
						}
						else if (r.mode == EXPR_MODE_TOGGLE) {
							r.active = !r.active;
							act.down = r.active;
							act.tap = false;
							actions.push_back(act);
						}
					}
				}
			}
			else {
				r.detectStartMs = 0;
				r.triggeredThisHold = false;
				if (r.mode == EXPR_MODE_HOLD && r.active) {
					std::vector<KeyboardCode> keys = CollectKeys(r);
					r.active = false;
					if (!keys.empty()) {
						PendingAction act;
						act.keys = keys;
						act.down = false;
						act.tap = false;
						actions.push_back(act);
					}
				}
			}
		}
	}

	for (size_t i = 0; i < actions.size(); ++i) {
		DispatchComboAsync(actions[i].keys, actions[i].down, actions[i].tap);
	}
}

void CExpressionManager::GetLiveStatus(wxString& labelOut, int& confPctOut, float& tiltDegOut, bool& validOut) const
{
	wxCriticalSectionLocker lock(m_cs);
	labelOut = m_liveLabel;
	confPctOut = m_liveConfPct;
	tiltDegOut = m_liveTiltDeg;
	validOut = m_liveValid;
}

wxString CExpressionManager::GetExpressionName(EExpressionType expr)
{
	switch (expr) {
	case EXPR_SURPRISED:  return _("Surprised / Open mouth");
	case EXPR_HAPPY:      return _("Smile");
	case EXPR_ANGRY:      return _("Frown / Angry");
	case EXPR_SAD:        return _("Sad");
	case EXPR_FEARFUL:    return _("Wide eyes");
	case EXPR_DISGUST:    return _("Grimace");
	case EXPR_TILT_LEFT:  return _("Head tilt left");
	case EXPR_TILT_RIGHT: return _("Head tilt right");
	default:              return _T("?");
	}
}

void CExpressionManager::InitDefaults()
{
	ReleaseAll();
	wxCriticalSectionLocker lock(m_cs);
	m_enabled = false; // Zero extra CPU until the user explicitly turns it ON
	m_rules.clear();
}

void CExpressionManager::WriteProfileData(wxConfigBase* pConfObj)
{
	wxCriticalSectionLocker lock(m_cs);
	pConfObj->DeleteGroup(_T("expressions"));
	pConfObj->SetPath(_T("expressions"));

	pConfObj->Write(_T("enabled"), m_enabled);
	pConfObj->Write(_T("computeDevice"), m_computeDevice);
	pConfObj->Write(_T("count"), (long)m_rules.size());

	for (size_t i = 0; i < m_rules.size(); ++i) {
		wxString prefix = wxString::Format(_T("rule%lu_"), (unsigned long)i);
		pConfObj->Write(prefix + _T("expr"), (long)m_rules[i].expression);
		pConfObj->Write(prefix + _T("customName"), m_rules[i].customName);
		pConfObj->Write(prefix + _T("keyCount"), (long)m_rules[i].keyCount);
		pConfObj->Write(prefix + _T("key0"), (long)m_rules[i].keys[0].get_native());
		pConfObj->Write(prefix + _T("key1"), (long)m_rules[i].keys[1].get_native());
		pConfObj->Write(prefix + _T("key2"), (long)m_rules[i].keys[2].get_native());
		pConfObj->Write(prefix + _T("mode"), (long)m_rules[i].mode);
		pConfObj->Write(prefix + _T("conf"), (long)m_rules[i].minConfidencePct);
		pConfObj->Write(prefix + _T("holdMs"), (long)m_rules[i].holdMs);
		pConfObj->Write(prefix + _T("cooldownMs"), (long)m_rules[i].cooldownMs);
	}

	pConfObj->SetPath(_T(".."));
}

void CExpressionManager::ReadProfileData(wxConfigBase* pConfObj)
{
	if (!pConfObj->HasGroup(_T("expressions")))
		return;

	pConfObj->SetPath(_T("expressions"));

	bool enabled = false;
	pConfObj->Read(_T("enabled"), &enabled, false);

	wxString computeDevice;
	pConfObj->Read(_T("computeDevice"), &computeDevice, wxEmptyString);

	long count = 0;
	pConfObj->Read(_T("count"), &count, 0);
	if (count < 0) count = 0;

	std::vector<ExpressionRule> loaded;
	for (long i = 0; i < count; ++i) {
		wxString prefix = wxString::Format(_T("rule%ld_"), i);
		long exprVal = 0, keyCountVal = 1, k0 = 0, k1 = 0, k2 = 0;
		long modeVal = 0, confVal = 65, holdVal = 350, cdVal = 700;

		wxString customName;
		pConfObj->Read(prefix + _T("expr"), &exprVal, 0);
		pConfObj->Read(prefix + _T("customName"), &customName, wxEmptyString);
		pConfObj->Read(prefix + _T("keyCount"), &keyCountVal, 1);
		pConfObj->Read(prefix + _T("key0"), &k0, 0);
		pConfObj->Read(prefix + _T("key1"), &k1, 0);
		pConfObj->Read(prefix + _T("key2"), &k2, 0);
		pConfObj->Read(prefix + _T("mode"), &modeVal, 0);
		pConfObj->Read(prefix + _T("conf"), &confVal, 65);
		pConfObj->Read(prefix + _T("holdMs"), &holdVal, 350);
		pConfObj->Read(prefix + _T("cooldownMs"), &cdVal, 700);

		ExpressionRule r;
		r.expression = (EExpressionType)exprVal;
		r.customName = customName;
		r.keyCount = (unsigned int)keyCountVal;
		r.keys[0] = KeyboardCode((int)k0);
		r.keys[1] = KeyboardCode((int)k1);
		r.keys[2] = KeyboardCode((int)k2);
		r.mode = (EExprActionMode)modeVal;
		r.minConfidencePct = (unsigned int)confVal;
		r.holdMs = (unsigned int)holdVal;
		r.cooldownMs = (unsigned int)cdVal;
		loaded.push_back(r);
	}

	pConfObj->SetPath(_T(".."));

	ReleaseAll();
	{
		wxCriticalSectionLocker lock(m_cs);
		m_rules.clear();
		m_enabled = enabled;
		if (!computeDevice.IsEmpty()) {
			m_computeDevice = computeDevice;
		}
	}
	if (!computeDevice.IsEmpty()) {
		m_ovEngine.SetPreferredDevice(computeDevice);
	}
	for (size_t i = 0; i < loaded.size(); ++i) {
		AddRule(loaded[i]);
	}
}
