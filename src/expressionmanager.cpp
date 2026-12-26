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
#include "timeutil.h"
#include "simplelog.h"

#include <opencv2/calib3d.hpp>
#include <opencv2/imgproc.hpp>
#include <wx/app.h>
#include <wx/intl.h>
#include <algorithm>
#include <cmath>
#include <fstream>

static const int kFerIndexForExpr[EXPR_COUNT] = {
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

CExpressionManager::CExpressionManager()
	: m_hasModel(false)
	, m_enabled(false)
	, m_stopping(false)
	, m_liveConfPct(0)
	, m_liveTiltDeg(0.0f)
	, m_liveValid(false)
{
}

CExpressionManager::~CExpressionManager()
{
	SetStopping(true);
	ReleaseAll();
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
	if (r.expression < 0 || r.expression >= EXPR_COUNT) r.expression = EXPR_SURPRISED;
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

void CExpressionManager::SetRuleExpression(size_t index, EExpressionType expr)
{
	std::vector<KeyboardCode> toRelease;
	{
		wxCriticalSectionLocker lock(m_cs);
		if (index >= m_rules.size()) return;
		ReleaseRuleLocked(m_rules[index], toRelease);
		if (expr < 0 || expr >= EXPR_COUNT) expr = EXPR_SURPRISED;
		m_rules[index].expression = expr;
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

void CExpressionManager::ProcessFace(const cv::Mat& bgrImage, const DetectedFace& face)
{
	bool enabled = false;
	bool hasModel = false;
	bool stopping = false;
	{
		wxCriticalSectionLocker lock(m_cs);
		enabled = m_enabled;
		hasModel = m_hasModel;
		stopping = m_stopping;
	}
	if (!enabled || stopping) return;
	if (!face.hasLandmarks || bgrImage.empty() || bgrImage.channels() != 3) return;

	// Compute head roll/tilt angle from YuNet eye landmarks
	const double pi = 3.14159265358979323846;
	float tiltDeg = (float)(std::atan2(
		face.leftEye.y - face.rightEye.y,
		face.leftEye.x - face.rightEye.x) * (180.0 / pi));

	// Run MobileFaceNet FER if model is available
	float probs[7] = { 0.0f };
	bool ferValid = false;
	int bestIdx = 4; // neutral
	float bestProb = 0.0f;

	if (hasModel) {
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

			if (!trans.empty()) {
				cv::Mat aligned;
				cv::warpAffine(bgrImage, aligned, trans, cv::Size(112, 112));
				aligned.convertTo(aligned, CV_32F, 1.0 / 255.0);
				aligned -= cv::Scalar(0.5, 0.5, 0.5);
				aligned /= cv::Scalar(0.5, 0.5, 0.5);

				cv::Mat blob = cv::dnn::blobFromImage(aligned);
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
						probs[i] = std::exp(logits[i] - maxLogit);
						sumExp += probs[i];
					}
					if (sumExp > 1e-6f) {
						for (int i = 0; i < 7; ++i) {
							probs[i] /= sumExp;
							if (probs[i] > bestProb) {
								bestProb = probs[i];
								bestIdx = i;
							}
						}
						ferValid = true;
					}
				}
			}
		}
		catch (const cv::Exception& e) {
			SLOG_WARNING("FER inference error: %s", e.what());
		}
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
		m_liveValid = true;
		m_liveTiltDeg = tiltDeg;
		if (ferValid) {
			m_liveLabel = wxString::FromUTF8(kFerNames[bestIdx]);
			m_liveConfPct = (int)(bestProb * 100.0f + 0.5f);
		}
		else {
			m_liveLabel = _T("-");
			m_liveConfPct = 0;
		}

		for (size_t i = 0; i < m_rules.size(); ++i) {
			ExpressionRule& r = m_rules[i];
			bool detected = false;

			if (r.expression == EXPR_TILT_LEFT) {
				float minDeg = 10.0f + ((float)r.minConfidencePct - 50.0f) * 0.25f;
				detected = (tiltDeg >= minDeg);
			}
			else if (r.expression == EXPR_TILT_RIGHT) {
				float minDeg = 10.0f + ((float)r.minConfidencePct - 50.0f) * 0.25f;
				detected = (tiltDeg <= -minDeg);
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
	pConfObj->Write(_T("count"), (long)m_rules.size());

	for (size_t i = 0; i < m_rules.size(); ++i) {
		wxString prefix = wxString::Format(_T("rule%lu_"), (unsigned long)i);
		pConfObj->Write(prefix + _T("expr"), (long)m_rules[i].expression);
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

	long count = 0;
	pConfObj->Read(_T("count"), &count, 0);
	if (count < 0) count = 0;

	std::vector<ExpressionRule> loaded;
	for (long i = 0; i < count; ++i) {
		wxString prefix = wxString::Format(_T("rule%ld_"), i);
		long exprVal = 0, keyCountVal = 1, k0 = 0, k1 = 0, k2 = 0;
		long modeVal = 0, confVal = 65, holdVal = 350, cdVal = 700;

		pConfObj->Read(prefix + _T("expr"), &exprVal, 0);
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
	}
	for (size_t i = 0; i < loaded.size(); ++i) {
		AddRule(loaded[i]);
	}
}
