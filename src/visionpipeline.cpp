/////////////////////////////////////////////////////////////////////////////
// Copyright:   (C) 2008-19 Cesar Mauri Loba - CREA Software Systems
// 
//  This program is free software: you can redistribute it and/or modify
//  it under the terms of the GNU General Public License as published by
//  the Free Software Foundation, either version 3 of the License, or
//  (at your option) any later version.
//
//  This program is distributed in the hope that it will be useful,
//  but WITHOUT ANY WARRANTY; without even the implied warranty of
//  MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
//  GNU General Public License for more details.
//
//  You should have received a copy of the GNU General Public License
//  along with this program.  If not, see <http://www.gnu.org/licenses/>.
/////////////////////////////////////////////////////////////////////////////
#include "visionpipeline.h"
#include "sampleutils.h"
#include "eviacamapp.h"
#include "viacamcontroller.h"

#include "crvimage.h"
#include "timeutil.h"
#include "paths.h"
#include "simplelog.h"

#include <opencv2/imgproc/imgproc.hpp>
#include <opencv2/imgproc/imgproc_c.h>
#include <opencv2/video/tracking.hpp>
#include <opencv2/core/mat.hpp>
#include <opencv2/core/core_c.h>
#include <opencv2/video/tracking.hpp>

#include <math.h>
#include <cmath>
#include <algorithm>
#include <wx/msgdlg.h>
#include <wx/stdpaths.h>
#include <wx/filename.h>

// Constants
#define DEFAULT_TRACK_AREA_WIDTH_PERCENT 0.50f
#define DEFAULT_TRACK_AREA_HEIGHT_PERCENT 0.30f
#define DEFAULT_TRACK_AREA_X_CENTER_PERCENT 0.5f
#define DEFAULT_TRACK_AREA_Y_CENTER_PERCENT 0.5f
#define DEFAULT_FACE_DETECTION_TIMEOUT 5000
#define COLOR_DEGRADATION_TIME 5000

using namespace cv;

static bool safeHaarCascadeLoad(CascadeClassifier& c, const char *fileName) {
	std::string fileName0(fileName);
	bool result = false;

	try {
		result= c.load(fileName0);
	}
	catch (cv::Exception& e) {
		SLOG_WARNING("Cannot load haar cascade: %s", e.what());
	}
	catch (...) {
		SLOG_WARNING("Error loading haar cascade");
	}

	return result;
}

CVisionPipeline::CVisionPipeline (wxThreadKind kind) 
: wxThread (kind)
// Actually it is not needed all the features a condition object offers, but
// we use it because we need a timeout based wait call. The associated mutex
// is not used at all.
, m_condition(m_mutex)
, m_captureModeActive(false)
, m_faceLocationStatus(0) // 0 -> none, 1 -> hard lock/re-acquire, 2 -> gentle drift correction
, m_faceLocked(false)
, m_lockedFaceBox()
, m_lastFaceConfirmMs(0)
, m_lowCornersFrames(0)
, m_onlyMyFace(false)
, m_lastIdentityVerifyMs(0)
, m_hasFaceLandmarks(false)
, m_enrollActive(false)
, m_enrollCompleted(false)
, m_enrollFaceVisible(false)
, m_enrollTarget(20)
, m_lastEnrollSampleMs(0)
{
	InitDefaults();

	m_isRunning= false;
	m_trackAreaTimeout.SetWaitTimeMs(COLOR_DEGRADATION_TIME);

	//
	// Load YuNet & SFace ONNX models (OpenCV 4.6+)
	//
	wxString dataDir = eviacam::GetDataDir();
	wxString yunetPath = dataDir + _T("/models/face_detection_yunet_2022mar.onnx");
	wxString sfacePath = dataDir + _T("/models/face_recognition_sface_2021dec.onnx");
	if (!wxFileName::FileExists(yunetPath))
		yunetPath = dataDir + _T("/face_detection_yunet_2022mar.onnx");
	if (!wxFileName::FileExists(sfacePath))
		sfacePath = dataDir + _T("/face_recognition_sface_2021dec.onnx");

	m_faceIdentity.LoadModels(
		std::string(yunetPath.mb_str(wxConvUTF8)),
		std::string(sfacePath.mb_str(wxConvUTF8)));

	// Load previously enrolled personal face profile if available
	wxString profilePath = GetFaceProfilePath();
	m_faceIdentity.LoadProfile(std::string(profilePath.mb_str(wxConvUTF8)));

	// Initialize OpenVINO hardware engine (NPU / GPU / CPU) + MediaPipe 52 Blendshapes
	wxString ovCacheDir = wxStandardPaths::Get().GetUserDataDir() + wxFileName::GetPathSeparator() + _T("ov_cache");
	m_expressionManager.InitHardwareEngine(ovCacheDir);

	wxString lmPath = dataDir + _T("/models/face_landmarks_detector.tflite");
	wxString bsPath = dataDir + _T("/models/face_blendshapes.tflite");
	if (!wxFileName::FileExists(lmPath))
		lmPath = dataDir + _T("/face_landmarks_detector.tflite");
	if (!wxFileName::FileExists(bsPath))
		bsPath = dataDir + _T("/face_blendshapes.tflite");
	m_expressionManager.LoadBlendshapeModels(
		std::string(lmPath.mb_str(wxConvUTF8)),
		std::string(bsPath.mb_str(wxConvUTF8)));

	// Load facial expression recognition ONNX model (fallback when Blendshapes unavailable)
	wxString ferPath = dataDir + _T("/models/facial_expression_recognition_mobilefacenet_2022july.onnx");
	if (!wxFileName::FileExists(ferPath))
		ferPath = dataDir + _T("/facial_expression_recognition_mobilefacenet_2022july.onnx");
	m_expressionManager.LoadModel(std::string(ferPath.mb_str(wxConvUTF8)));

	// Load custom trained expressions (and remember path + sample dir for future saves)
	wxString customExprDir = wxStandardPaths::Get().GetUserDataDir() + wxFileName::GetPathSeparator() + _T("expr_samples");
	m_expressionManager.SetCustomSamplesBaseDir(customExprDir);
	wxString customExprPath = GetCustomExpressionsPath();
	m_expressionManager.LoadCustomExpressions(std::string(customExprPath.mb_str(wxConvUTF8)));

	//
	// Load face haarcascade (fallback if YuNet ONNX model is unavailable)
	//
	wxString cascadePath (dataDir + _T("/haarcascade_frontalface_default.xml"));
	bool result = safeHaarCascadeLoad(m_faceCascade, cascadePath.mb_str(wxConvUTF8));
	if (!result) {
		// For OpenCV 2 on linux
		result = safeHaarCascadeLoad(m_faceCascade,
			"/usr/share/opencv/haarcascades/haarcascade_frontalface_default.xml");
	}

	if (!result) {
		// For OpenCV 3	on linux
		result = safeHaarCascadeLoad(m_faceCascade,
			"/usr/share/OpenCV/haarcascades/haarcascade_frontalface_default.xml");
	}

	if (!result) {
		// For OpenCV 4	on linux
		result = safeHaarCascadeLoad(m_faceCascade,
			"/usr/share/opencv4/haarcascades/haarcascade_frontalface_default.xml");
	}

	if (!result && !m_faceIdentity.HasDetector()) {
		wxMessageDialog dlg (NULL, _("The face localization option is not enabled."),
			_T("Enable Viacam"), wxICON_ERROR | wxOK );
		dlg.ShowModal();
		return;
	}

	// Create and start face detection thread
	if (Create() == wxTHREAD_NO_ERROR) {
#if defined (WIN32)
		// On linux this ends up calling setpriority syscall which changes
		// the priority of the whole process :-( (see wxWidgets threadpsx.cpp)
		// TODO: implement it using pthreads
		SetPriority (WXTHREAD_MIN_PRIORITY);
#endif
		m_isRunning= true;
		Run();
	}
}

CVisionPipeline::~CVisionPipeline () {
	Stop();
}

void CVisionPipeline::Stop()
{
	m_expressionManager.SetStopping(true);
	m_expressionManager.ReleaseAll();
	if (m_isRunning) {
		m_isRunning = false;
		m_condition.Signal();
		Wait();
	}
}

wxString CVisionPipeline::GetFaceProfilePath() const
{
	wxString userDir = wxStandardPaths::Get().GetUserDataDir();
	return userDir + wxFileName::GetPathSeparator() + _T("face_profile.yml");
}

wxString CVisionPipeline::GetCustomExpressionsPath() const
{
	wxString userDir = wxStandardPaths::Get().GetUserDataDir();
	return userDir + wxFileName::GetPathSeparator() + _T("custom_expressions.yml");
}

void CVisionPipeline::SetOnlyMyFace(bool state)
{
	m_imageCopyMutex.Enter();
	m_onlyMyFace = state;
	m_lastIdentityVerifyMs = 0;
	if (state) {
		m_faceLocked = false;
	}
	m_imageCopyMutex.Leave();
}

size_t CVisionPipeline::GetEnrolledFaceCount() const
{
	m_imageCopyMutex.Enter();
	size_t cnt = m_faceIdentity.GetEnrolledCount();
	m_imageCopyMutex.Leave();
	return cnt;
}

bool CVisionPipeline::HasEnrolledFaceProfile() const
{
	m_imageCopyMutex.Enter();
	bool has = m_faceIdentity.HasEnrolledProfile();
	m_imageCopyMutex.Leave();
	return has;
}

void CVisionPipeline::ClearEnrolledFaceProfile()
{
	m_imageCopyMutex.Enter();
	m_faceIdentity.ClearEnrolled();
	m_onlyMyFace = false;
	m_faceLocked = false;
	m_lastIdentityVerifyMs = 0;
	m_imageCopyMutex.Leave();

	wxString profilePath = GetFaceProfilePath();
	if (wxFileName::FileExists(profilePath)) {
		wxRemoveFile(profilePath);
	}
	sampleutils::DeleteAllPngsInDir(GetFaceSamplesDir());
}

void CVisionPipeline::SetCaptureModeActive(bool active)
{
	m_imageCopyMutex.Enter();
	m_captureModeActive = active;
	m_imageCopyMutex.Leave();
}

bool CVisionPipeline::GetLatestCameraFrame(cv::Mat& bgrOut) const
{
	m_imageCopyMutex.Enter();
	if (m_imgColorPrev.empty()) {
		m_imageCopyMutex.Leave();
		return false;
	}
	m_imgColorPrev.copyTo(bgrOut);
	m_imageCopyMutex.Leave();
	return !bgrOut.empty();
}

wxString CVisionPipeline::GetFaceSamplesDir() const
{
	wxString userDir = wxStandardPaths::Get().GetUserDataDir();
	return userDir + wxFileName::GetPathSeparator() + _T("face_samples");
}

wxString CVisionPipeline::GetFaceSampleThumbPath(size_t index) const
{
	return GetFaceSamplesDir() + wxFileName::GetPathSeparator() +
		wxString::Format(_T("sample_%02lu.png"), (unsigned long)index);
}

bool CVisionPipeline::CaptureFaceSampleNow(cv::Mat& outEmbedding, cv::Mat& outThumbBgr, cv::Rect& outFaceBox)
{
	cv::Mat frame;
	if (!GetLatestCameraFrame(frame) || frame.channels() != 3)
		return false;

	wxCriticalSectionLocker aiLock(m_aiMutex);
	if (!m_faceIdentity.HasDetector() || !m_faceIdentity.HasRecognizer())
		return false;

	std::vector<DetectedFace> detected;
	m_faceIdentity.DetectFaces(frame, detected);

	int bestIdx = -1;
	float bestArea = 0.0f;
	for (size_t i = 0; i < detected.size(); ++i) {
		if (detected[i].detScore < 0.70f) continue;
		float area = (float)(detected[i].box.width * detected[i].box.height);
		if (area > bestArea) {
			bestArea = area;
			bestIdx = (int)i;
		}
	}
	if (bestIdx < 0) return false;

	const DetectedFace& face = detected[bestIdx];
	if (!m_faceIdentity.ExtractEmbedding(frame, face, outEmbedding))
		return false;

	outFaceBox = face.box;
	outThumbBgr = sampleutils::ExtractFaceThumbBgr(frame, face.box, 112);
	return true;
}

bool CVisionPipeline::CaptureExpressionSampleNow(cv::Mat& outFeature, cv::Mat& outThumbBgr, cv::Rect& outFaceBox)
{
	cv::Mat frame;
	if (!GetLatestCameraFrame(frame) || frame.channels() != 3)
		return false;

	wxCriticalSectionLocker aiLock(m_aiMutex);
	if (!m_faceIdentity.HasDetector())
		return false;

	std::vector<DetectedFace> detected;
	m_faceIdentity.DetectFaces(frame, detected);

	int bestIdx = -1;
	float bestArea = 0.0f;
	for (size_t i = 0; i < detected.size(); ++i) {
		if (detected[i].detScore < 0.70f) continue;
		float area = (float)(detected[i].box.width * detected[i].box.height);
		if (area > bestArea) {
			bestArea = area;
			bestIdx = (int)i;
		}
	}
	if (bestIdx < 0) return false;

	const DetectedFace& face = detected[bestIdx];
	if (!m_expressionManager.ExtractFeatureFromFrame(frame, face, outFeature))
		return false;

	outFaceBox = face.box;
	outThumbBgr = sampleutils::ExtractFaceThumbBgr(frame, face.box, 112);
	return true;
}

bool CVisionPipeline::CommitEnrolledFaceSamples(const std::vector<cv::Mat>& embeddings, const std::vector<cv::Mat>& thumbsBgr)
{
	if (embeddings.empty()) return false;

	m_imageCopyMutex.Enter();
	m_faceIdentity.SetEnrolledEmbeddings(embeddings);
	m_onlyMyFace = true;
	m_faceLocked = false;
	m_lastIdentityVerifyMs = 0;
	m_imageCopyMutex.Leave();

	wxString userDir = wxStandardPaths::Get().GetUserDataDir();
	if (!wxDirExists(userDir)) {
		wxFileName::Mkdir(userDir, wxS_DIR_DEFAULT, wxPATH_MKDIR_FULL);
	}
	wxString profilePath = GetFaceProfilePath();
	bool saved = m_faceIdentity.SaveProfile(std::string(profilePath.mb_str(wxConvUTF8)));

	wxString samplesDir = GetFaceSamplesDir();
	sampleutils::DeleteAllPngsInDir(samplesDir);
	for (size_t i = 0; i < thumbsBgr.size(); ++i) {
		if (!thumbsBgr[i].empty()) {
			sampleutils::SaveBgrMatPng(thumbsBgr[i], GetFaceSampleThumbPath(i));
		}
	}

	m_waitTime.Reset();
	m_trackAreaTimeout.Reset();
	return saved;
}

bool CVisionPipeline::ReplaceEnrolledFaceSamples(const std::vector<size_t>& indices,
	const std::vector<cv::Mat>& newEmbeddings, const std::vector<cv::Mat>& newThumbsBgr)
{
	if (indices.size() != newEmbeddings.size()) return false;

	m_imageCopyMutex.Enter();
	std::vector<cv::Mat> current = m_faceIdentity.GetEnrolledEmbeddingsCopy();
	for (size_t k = 0; k < indices.size(); ++k) {
		if (indices[k] < current.size() && !newEmbeddings[k].empty()) {
			current[indices[k]] = newEmbeddings[k].clone();
		}
	}
	m_faceIdentity.SetEnrolledEmbeddings(current);
	m_lastIdentityVerifyMs = 0;
	m_imageCopyMutex.Leave();

	wxString profilePath = GetFaceProfilePath();
	bool saved = m_faceIdentity.SaveProfile(std::string(profilePath.mb_str(wxConvUTF8)));

	for (size_t k = 0; k < indices.size() && k < newThumbsBgr.size(); ++k) {
		if (!newThumbsBgr[k].empty()) {
			sampleutils::SaveBgrMatPng(newThumbsBgr[k], GetFaceSampleThumbPath(indices[k]));
		}
	}
	return saved;
}

bool CVisionPipeline::StartFaceEnrollment(int targetSamples)
{
	if (!IsFaceIdentityAvailable()) return false;
	if (targetSamples < 5) targetSamples = 5;
	if (targetSamples > 40) targetSamples = 40;

	m_imageCopyMutex.Enter();
	m_enrollSamples.clear();
	m_enrollTarget = targetSamples;
	m_enrollCompleted = false;
	m_enrollFaceVisible = false;
	m_lastEnrollSampleMs = 0;
	m_enrollActive = true;
	m_imageCopyMutex.Leave();

	m_condition.Signal();
	return true;
}

void CVisionPipeline::CancelFaceEnrollment()
{
	m_imageCopyMutex.Enter();
	m_enrollActive = false;
	m_enrollCompleted = false;
	m_enrollFaceVisible = false;
	m_enrollSamples.clear();
	m_imageCopyMutex.Leave();
}

void CVisionPipeline::GetFaceEnrollmentProgress(bool& active, int& captured, int& target, bool& completed, bool& faceVisible) const
{
	m_imageCopyMutex.Enter();
	active = m_enrollActive;
	captured = (int)m_enrollSamples.size();
	target = m_enrollTarget;
	completed = m_enrollCompleted;
	faceVisible = m_enrollFaceVisible;
	m_imageCopyMutex.Leave();
}

wxThreadError CVisionPipeline::Create(unsigned int stackSize)
{
	return wxThread::Create (stackSize);
}

// Low-priority secondary thread where face localization & identity recognition occur
wxThread::ExitCode CVisionPipeline::Entry( )
{
	unsigned long ts1 = 0;
	for (;;) {
		m_condition.WaitTimeout(1000);
		if (!m_isRunning) {
			break;
		}

		bool enrollActive = false;
		bool captureActive = false;
		m_imageCopyMutex.Enter();
		enrollActive = m_enrollActive;
		captureActive = m_captureModeActive;
		m_imageCopyMutex.Leave();
		if (captureActive) continue;
		bool exprTraining = m_expressionManager.IsCustomTrainingActive();

		unsigned long period = (enrollActive || exprTraining) ? 180UL : (unsigned long)m_threadPeriod;
		if (!enrollActive && !exprTraining && m_expressionManager.GetEnabled() && period > 180UL) {
			period = 180UL;
		}
		unsigned long now = CTimeUtil::GetMiliCount();
		if (now - ts1 >= period) {
			ts1 = CTimeUtil::GetMiliCount();

			m_imageCopyMutex.Enter();
			if (m_imgColorPrev.empty() || m_captureModeActive) {
				m_imageCopyMutex.Leave();
				continue;
			}
			m_imgColorPrev.copyTo(m_imgThread);
			enrollActive = m_enrollActive;
			m_imageCopyMutex.Leave();
			exprTraining = m_expressionManager.IsCustomTrainingActive();

			wxCriticalSectionLocker aiLock(m_aiMutex);
			if (enrollActive) {
				ProcessFaceEnrollmentFrame(m_imgThread);
			}
			else if (exprTraining) {
				ProcessExpressionTrainingFrame(m_imgThread);
			}
			else {
				ComputeFaceTrackArea(m_imgThread);
			}
		}
	}
	return 0;
}

void CVisionPipeline::ProcessFaceEnrollmentFrame(const cv::Mat& colorImage)
{
	if (colorImage.empty() || colorImage.channels() != 3) return;
	if (!IsFaceIdentityAvailable()) {
		CancelFaceEnrollment();
		return;
	}

	std::vector<DetectedFace> detected;
	m_faceIdentity.DetectFaces(colorImage, detected);

	int bestIdx = -1;
	float bestArea = 0.0f;
	for (size_t i = 0; i < detected.size(); ++i) {
		if (detected[i].detScore < 0.75f) continue;
		float area = (float)(detected[i].box.width * detected[i].box.height);
		if (area > bestArea) {
			bestArea = area;
			bestIdx = (int)i;
		}
	}

	if (bestIdx < 0) {
		m_imageCopyMutex.Enter();
		m_enrollFaceVisible = false;
		m_imageCopyMutex.Leave();
		return;
	}

	const DetectedFace& face = detected[bestIdx];
	unsigned long nowMs = CTimeUtil::GetMiliCount();

	bool needCapture = false;
	m_imageCopyMutex.Enter();
	m_enrollFaceVisible = true;
	if (m_enrollActive && (m_lastEnrollSampleMs == 0 || (nowMs >= m_lastEnrollSampleMs && (nowMs - m_lastEnrollSampleMs) >= 250UL))) {
		needCapture = true;
	}
	m_imageCopyMutex.Leave();

	if (!needCapture) return;

	cv::Mat embedding;
	if (!m_faceIdentity.ExtractEmbedding(colorImage, face, embedding))
		return;

	bool finishNow = false;
	std::vector<cv::Mat> samplesToSave;

	m_imageCopyMutex.Enter();
	if (m_enrollActive) {
		m_enrollSamples.push_back(embedding);
		m_lastEnrollSampleMs = CTimeUtil::GetMiliCount();
		if ((int)m_enrollSamples.size() >= m_enrollTarget) {
			samplesToSave = m_enrollSamples;
			m_faceIdentity.SetEnrolledEmbeddings(m_enrollSamples);
			m_onlyMyFace = true;
			m_enrollActive = false;
			m_enrollCompleted = true;
			m_faceLocation = face.box;
			m_faceLocationStatus = 1;
			m_faceLocked = true;
			m_lastFaceConfirmMs = m_lastEnrollSampleMs;
			m_lastIdentityVerifyMs = m_lastEnrollSampleMs;
			if (face.hasLandmarks) {
				m_hasFaceLandmarks = true;
				m_rightEye = face.rightEye;
				m_leftEye = face.leftEye;
				m_noseTip = face.noseTip;
				m_rightMouth = face.rightMouth;
				m_leftMouth = face.leftMouth;
			}
			finishNow = true;
		}
	}
	m_imageCopyMutex.Leave();

	if (finishNow) {
		wxString userDir = wxStandardPaths::Get().GetUserDataDir();
		if (!wxDirExists(userDir)) {
			wxFileName::Mkdir(userDir, wxS_DIR_DEFAULT, wxPATH_MKDIR_FULL);
		}
		wxString profilePath = GetFaceProfilePath();
		m_faceIdentity.SaveProfile(std::string(profilePath.mb_str(wxConvUTF8)));
		m_waitTime.Reset();
		m_trackAreaTimeout.Reset();
	}
}

void CVisionPipeline::ProcessExpressionTrainingFrame(const cv::Mat& colorImage)
{
	if (colorImage.empty() || colorImage.channels() != 3) return;
	if (!m_faceIdentity.HasDetector()) {
		m_expressionManager.CancelCustomTraining();
		return;
	}

	std::vector<DetectedFace> detected;
	m_faceIdentity.DetectFaces(colorImage, detected);

	int bestIdx = -1;
	float bestArea = 0.0f;
	for (size_t i = 0; i < detected.size(); ++i) {
		if (detected[i].detScore < 0.70f) continue;
		float area = (float)(detected[i].box.width * detected[i].box.height);
		if (area > bestArea) {
			bestArea = area;
			bestIdx = (int)i;
		}
	}

	if (bestIdx < 0) {
		m_expressionManager.NotifyNoFaceDuringTraining();
		return;
	}

	m_expressionManager.ProcessTrainingFrame(colorImage, detected[bestIdx]);
}

void CVisionPipeline::ComputeFaceTrackArea (const cv::Mat& colorImage)
{
	const bool exprEnabled = m_expressionManager.GetEnabled();
	if (!m_trackFace && !exprEnabled) return;
	if (colorImage.empty() || colorImage.cols < 20 || colorImage.rows < 20) return;

	if (!m_trackFace && exprEnabled) {
		if (!m_faceIdentity.HasDetector()) return;
		std::vector<DetectedFace> detected;
		m_faceIdentity.DetectFaces(colorImage, detected);
		int bestIdx = -1;
		float bestArea = 0.0f;
		for (size_t i = 0; i < detected.size(); ++i) {
			float area = (float)(detected[i].box.width * detected[i].box.height);
			if (area > bestArea) {
				bestArea = area;
				bestIdx = (int)i;
			}
		}
		if (bestIdx >= 0) {
			m_expressionManager.ProcessFace(colorImage, detected[bestIdx]);
		}
		return;
	}

	bool locked = false;
	cv::Rect2f lockedBox;
	unsigned long lastConfirmMs = 0;
	unsigned long lastVerifyMs = 0;
	int currentStatus = 0;
	bool onlyMyFace = false;
	bool hasProfile = false;

	m_imageCopyMutex.Enter();
	locked = m_faceLocked;
	lockedBox = m_lockedFaceBox;
	lastConfirmMs = m_lastFaceConfirmMs;
	lastVerifyMs = m_lastIdentityVerifyMs;
	currentStatus = m_faceLocationStatus;
	onlyMyFace = m_onlyMyFace;
	hasProfile = m_faceIdentity.HasEnrolledProfile();
	m_imageCopyMutex.Leave();

	if (currentStatus != 0) return; // Pending update not yet consumed by tracker

	const unsigned long nowMs = CTimeUtil::GetMiliCount();

	//
	// Primary path: YuNet detector (+ optional SFace identity verification)
	//
	if (m_faceIdentity.HasDetector()) {
		std::vector<DetectedFace> detected;
		m_faceIdentity.DetectFaces(colorImage, detected);

		if (detected.empty()) {
			if (locked && nowMs >= lastConfirmMs && (nowMs - lastConfirmMs) >= 3000UL) {
				m_imageCopyMutex.Enter();
				m_faceLocked = false;
				m_imageCopyMutex.Leave();
			}
			return;
		}

		const bool useIdentity = (onlyMyFace && hasProfile && m_faceIdentity.HasRecognizer());
		const bool hasLockedBox = (locked && lockedBox.width >= 20.0f && lockedBox.height >= 20.0f);
		const float refCx = hasLockedBox ? (lockedBox.x + lockedBox.width * 0.5f) : (colorImage.cols * 0.5f);
		const float refCy = hasLockedBox ? (lockedBox.y + lockedBox.height * 0.5f) : (colorImage.rows * 0.5f);
		const float maxDim = hasLockedBox ? (std::max)(lockedBox.width, lockedBox.height) : 100.0f;

		auto isNearLocked = [&](const cv::Rect& cand) -> bool {
			if (!hasLockedBox) return false;
			float ccx = cand.x + cand.width * 0.5f;
			float ccy = cand.y + cand.height * 0.5f;
			float dist = (float)std::hypot(ccx - refCx, ccy - refCy);
			if (dist > 0.45f * maxDim) return false;
			float wRatio = (float)cand.width / lockedBox.width;
			float hRatio = (float)cand.height / lockedBox.height;
			return (wRatio >= 0.65f && wRatio <= 1.50f && hRatio >= 0.65f && hRatio <= 1.50f);
		};

		int chosenIdx = -1;
		bool hardAcquire = false;

		if (useIdentity) {
			bool singleNearLocked = (detected.size() == 1 && isNearLocked(detected[0].box));
			bool needVerify = (!locked || detected.size() > 1 || !singleNearLocked ||
				lastVerifyMs == 0 || (nowMs >= lastVerifyMs && (nowMs - lastVerifyMs) >= 1500UL));

			if (needVerify) {
				float bestScore = -1.0f;
				const float thresh = m_faceIdentity.GetMatchThreshold();
				for (size_t i = 0; i < detected.size(); ++i) {
					cv::Mat emb;
					if (!m_faceIdentity.ExtractEmbedding(colorImage, detected[i], emb))
						continue;
					float sim = -1.0f;
					m_imageCopyMutex.Enter();
					sim = m_faceIdentity.MatchEmbedding(emb);
					m_imageCopyMutex.Leave();

					detected[i].identityScore = sim;
					if (sim < thresh) continue;

					float bonus = isNearLocked(detected[i].box) ? 0.05f : 0.0f;
					if (sim + bonus > bestScore) {
						bestScore = sim + bonus;
						chosenIdx = (int)i;
					}
				}

				m_imageCopyMutex.Enter();
				m_lastIdentityVerifyMs = CTimeUtil::GetMiliCount();
				m_imageCopyMutex.Leave();

				if (chosenIdx < 0) {
					// Never jump onto someone else's face!
					if (locked && nowMs >= lastConfirmMs && (nowMs - lastConfirmMs) >= 3000UL) {
						m_imageCopyMutex.Enter();
						m_faceLocked = false;
						m_imageCopyMutex.Leave();
					}
					return;
				}
				hardAcquire = (!locked || !isNearLocked(detected[chosenIdx].box));
			}
			else {
				chosenIdx = 0;
				hardAcquire = false;
			}
		}
		else {
			// YuNet spatial continuity lock (no personal identity profile enabled)
			if (hasLockedBox) {
				float bestCost = 1e9f;
				for (size_t i = 0; i < detected.size(); ++i) {
					if (!isNearLocked(detected[i].box)) continue;
					float ccx = detected[i].box.x + detected[i].box.width * 0.5f;
					float ccy = detected[i].box.y + detected[i].box.height * 0.5f;
					float normDist = (float)std::hypot(ccx - refCx, ccy - refCy) / maxDim;
					float wRatio = (float)detected[i].box.width / lockedBox.width;
					float hRatio = (float)detected[i].box.height / lockedBox.height;
					float cost = normDist + 0.5f * (std::fabs(wRatio - 1.0f) + std::fabs(hRatio - 1.0f));
					if (cost < bestCost) {
						bestCost = cost;
						chosenIdx = (int)i;
					}
				}
				if (chosenIdx >= 0) {
					hardAcquire = false;
				}
				else if (nowMs >= lastConfirmMs && (nowMs - lastConfirmMs) < 3000UL) {
					return;
				}
			}

			if (chosenIdx < 0) {
				const float frameDiag = (float)std::hypot((float)colorImage.cols, (float)colorImage.rows);
				float bestScore = -1.0f;
				for (size_t i = 0; i < detected.size(); ++i) {
					float ccx = detected[i].box.x + detected[i].box.width * 0.5f;
					float ccy = detected[i].box.y + detected[i].box.height * 0.5f;
					float normDist = (float)std::hypot(ccx - refCx, ccy - refCy) / (frameDiag > 1.0f ? frameDiag : 1.0f);
					float area = (float)(detected[i].box.width * detected[i].box.height);
					float score = area / (1.0f + 2.0f * normDist);
					if (score > bestScore) {
						bestScore = score;
						chosenIdx = (int)i;
					}
				}
				hardAcquire = true;
			}
		}

		if (chosenIdx >= 0) {
			const DetectedFace& chosen = detected[chosenIdx];
			m_imageCopyMutex.Enter();
			m_faceLocation = chosen.box;
			m_faceLocationStatus = hardAcquire ? 1 : 2;
			m_faceLocked = true;
			m_lastFaceConfirmMs = CTimeUtil::GetMiliCount();
			if (chosen.hasLandmarks) {
				m_hasFaceLandmarks = true;
				m_rightEye = chosen.rightEye;
				m_leftEye = chosen.leftEye;
				m_noseTip = chosen.noseTip;
				m_rightMouth = chosen.rightMouth;
				m_leftMouth = chosen.leftMouth;
			}
			m_imageCopyMutex.Leave();

			m_waitTime.Reset();
			m_trackAreaTimeout.Reset();

			if (m_expressionManager.GetEnabled()) {
				m_expressionManager.ProcessFace(colorImage, chosen);
			}
		}
		return;
	}

	//
	// Fallback path: Haar Cascade (when YuNet ONNX model is not present)
	//
	if (m_faceCascade.empty()) return;
	cv::Mat image;
	if (colorImage.channels() == 3)
		cv::cvtColor(colorImage, image, cv::COLOR_BGR2GRAY);
	else
		image = colorImage;

	std::vector<Rect> faces;

	// Helper lambdas for safe clamping inside ComputeFaceTrackArea
	auto clampRect = [](const cv::Rect2f& r, int imgW, int imgH) -> cv::Rect {
		float x1 = (std::max)(0.0f, r.x);
		float y1 = (std::max)(0.0f, r.y);
		float x2 = (std::min)((float)imgW, r.x + r.width);
		float y2 = (std::min)((float)imgH, r.y + r.height);
		int ix1 = (int)floorf(x1);
		int iy1 = (int)floorf(y1);
		int ix2 = (int)ceilf(x2);
		int iy2 = (int)ceilf(y2);
		ix1 = (std::max)(0, (std::min)(ix1, imgW - 1));
		iy1 = (std::max)(0, (std::min)(iy1, imgH - 1));
		ix2 = (std::max)(ix1 + 1, (std::min)(ix2, imgW));
		iy2 = (std::max)(iy1 + 1, (std::min)(iy2, imgH));
		return cv::Rect(ix1, iy1, ix2 - ix1, iy2 - iy1);
	};

	// Case 1: already locked onto the user's face -> search locally only
	if (locked && lockedBox.width >= 20.0f && lockedBox.height >= 20.0f) {
		cv::Rect2f expanded(
			lockedBox.x - 0.6f * lockedBox.width,
			lockedBox.y - 0.6f * lockedBox.height,
			lockedBox.width * 2.2f,
			lockedBox.height * 2.2f);
		cv::Rect searchRoi = clampRect(expanded, image.cols, image.rows);

		if (searchRoi.width >= 55 && searchRoi.height >= 55) {
			m_faceCascade.detectMultiScale(
				image(searchRoi), faces, 1.2, 3,
				cv::CASCADE_DO_CANNY_PRUNING,
				cv::Size(55, 55));

			const float refCx = lockedBox.x + lockedBox.width * 0.5f;
			const float refCy = lockedBox.y + lockedBox.height * 0.5f;
			const float maxDim = (std::max)(lockedBox.width, lockedBox.height);
			const float maxDist = 0.45f * maxDim;

			int bestIdx = -1;
			float bestCost = 1e9f;
			cv::Rect bestFace;

			for (size_t i = 0; i < faces.size(); ++i) {
				cv::Rect cand(
					faces[i].x + searchRoi.x,
					faces[i].y + searchRoi.y,
					faces[i].width,
					faces[i].height);
				float candCx = cand.x + cand.width * 0.5f;
				float candCy = cand.y + cand.height * 0.5f;
				float dist = (float)std::hypot(candCx - refCx, candCy - refCy);
				if (dist > maxDist) continue;

				float wRatio = (float)cand.width / lockedBox.width;
				float hRatio = (float)cand.height / lockedBox.height;
				if (wRatio < 0.65f || wRatio > 1.50f || hRatio < 0.65f || hRatio > 1.50f) continue;

				float normDist = dist / maxDim;
				float sizeDiff = std::fabs(wRatio - 1.0f) + std::fabs(hRatio - 1.0f);
				float cost = normDist + 0.5f * sizeDiff;
				if (cost < bestCost) {
					bestCost = cost;
					bestIdx = (int)i;
					bestFace = cand;
				}
			}

			if (bestIdx >= 0) {
				m_imageCopyMutex.Enter();
				m_faceLocation = bestFace;
				m_faceLocationStatus = 2; // gentle drift correction
				m_lastFaceConfirmMs = CTimeUtil::GetMiliCount();
				m_imageCopyMutex.Leave();

				m_waitTime.Reset();
				m_trackAreaTimeout.Reset();
				return;
			}
		}

		// Grace period: let optical flow keep tracking smoothly during head turns/tilts
		if (nowMs >= lastConfirmMs && (nowMs - lastConfirmMs) < 3000UL) {
			return;
		}
	}

	// Case 2: not locked (or local confirmation expired >= 3000 ms) -> full-frame re-acquire
	faces.clear();
	m_faceCascade.detectMultiScale(
		image, faces, 1.2, 3,
		cv::CASCADE_DO_CANNY_PRUNING,
		cv::Size(65, 65));

	if (!faces.empty()) {
		const bool hasPrevBox = (lockedBox.width >= 20.0f && lockedBox.height >= 20.0f);
		const float refCx = hasPrevBox ? (lockedBox.x + lockedBox.width * 0.5f) : (image.cols * 0.5f);
		const float refCy = hasPrevBox ? (lockedBox.y + lockedBox.height * 0.5f) : (image.rows * 0.5f);
		const float frameDiag = (float)std::hypot((float)image.cols, (float)image.rows);

		int bestIdx = 0;
		float bestScore = -1.0f;
		for (size_t i = 0; i < faces.size(); ++i) {
			float candCx = faces[i].x + faces[i].width * 0.5f;
			float candCy = faces[i].y + faces[i].height * 0.5f;
			float normDist = (float)std::hypot(candCx - refCx, candCy - refCy) / (frameDiag > 1.0f ? frameDiag : 1.0f);
			float area = (float)(faces[i].width * faces[i].height);
			float score = area / (1.0f + 2.0f * normDist);
			if (score > bestScore) {
				bestScore = score;
				bestIdx = (int)i;
			}
		}

		m_imageCopyMutex.Enter();
		m_faceLocation = faces[bestIdx];
		m_faceLocationStatus = 1; // hard lock / re-acquire
		m_faceLocked = true;
		m_lastFaceConfirmMs = CTimeUtil::GetMiliCount();
		m_imageCopyMutex.Leave();

		m_waitTime.Reset();
		m_trackAreaTimeout.Reset();
	}
}

bool CVisionPipeline::IsFaceDetected () const
{
	return !m_waitTime.HasExpired();
}

static 
void DrawCorners(cv::Mat& image, const std::vector<Point2f>& corners, const cv::Scalar& color) {
	for (size_t i = 0; i < corners.size(); i++)
		cv::circle(image, corners[i], 1, color);
}

static cv::Rect2f ClampRect2fToImage(const cv::Rect2f& r, int imgW, int imgH) {
	cv::Rect2f out = r;
	if (out.width < 8.0f) out.width = 8.0f;
	if (out.height < 8.0f) out.height = 8.0f;
	if (out.width > (float)imgW) out.width = (float)imgW;
	if (out.height > (float)imgH) out.height = (float)imgH;
	if (out.x < 0.0f) out.x = 0.0f;
	if (out.y < 0.0f) out.y = 0.0f;
	if (out.x + out.width > (float)imgW) out.x = (float)imgW - out.width;
	if (out.y + out.height > (float)imgH) out.y = (float)imgH - out.height;
	return out;
}

static cv::Rect ClampRectToImage(const cv::Rect2f& r, int imgW, int imgH) {
	if (imgW < 8 || imgH < 8) return cv::Rect(0, 0, 0, 0);
	cv::Rect2f cf = ClampRect2fToImage(r, imgW, imgH);
	int x = (int)floorf(cf.x);
	int y = (int)floorf(cf.y);
	int w = (int)ceilf(cf.x + cf.width) - x;
	int h = (int)ceilf(cf.y + cf.height) - y;
	x = (std::max)(0, (std::min)(x, imgW - 8));
	y = (std::max)(0, (std::min)(y, imgH - 8));
	w = (std::max)(8, (std::min)(w, imgW - x));
	h = (std::max)(8, (std::min)(h, imgH - y));
	return cv::Rect(x, y, w, h);
}

static float ComputeMedian(std::vector<float>& vals) {
	if (vals.empty()) return 0.0f;
	size_t n = vals.size();
	size_t mid = n / 2;
	std::nth_element(vals.begin(), vals.begin() + mid, vals.end());
	float med = vals[mid];
	if ((n % 2) == 0) {
		std::nth_element(vals.begin(), vals.begin() + (mid - 1), vals.begin() + mid);
		med = 0.5f * (med + vals[mid - 1]);
	}
	return med;
}

void CVisionPipeline::NewTracker(cv::Mat &image, float &xVel, float &yVel)
{
	if (image.empty() || image.cols < 16 || image.rows < 16) {
		xVel = yVel = 0.0f;
		return;
	}

	cv::Rect2f trackArea;
	bool updateFeatures = false;

	if (m_faceLocationStatus == 1) {
		// Hard lock / initial acquisition
		trackArea = m_faceLocation;
		m_faceLocationStatus = 0;
		updateFeatures = true;
		m_lowCornersFrames = 0;
	}
	else {
		cv::Rect box;
		m_trackArea.GetBoxImg(image, box);
		trackArea = box;

		if (m_faceLocationStatus == 2) {
			// Gentle drift correction while locked (keep existing corners!)
			const float alpha = 0.2f;
			trackArea.x = trackArea.x * (1.0f - alpha) + (float)m_faceLocation.x * alpha;
			trackArea.y = trackArea.y * (1.0f - alpha) + (float)m_faceLocation.y * alpha;
			trackArea.width = trackArea.width * (1.0f - alpha) + (float)m_faceLocation.width * alpha;
			trackArea.height = trackArea.height * (1.0f - alpha) + (float)m_faceLocation.height * alpha;
			m_faceLocationStatus = 0;
		}

		if ((int)m_corners.size() < MIN_CORNERS) {
			updateFeatures = true;
		}
	}

	trackArea = ClampRect2fToImage(trackArea, image.cols, image.rows);

	if (updateFeatures) {
		cv::Rect2f featuresArea;
		bool usedLandmarks = false;

		if (m_hasFaceLandmarks) {
			float eyeMinX = (std::min)(m_rightEye.x, m_leftEye.x);
			float eyeMaxX = (std::max)(m_rightEye.x, m_leftEye.x);
			float eyeSpan = (std::max)(12.0f, eyeMaxX - eyeMinX);
			float eyeY = 0.5f * (m_rightEye.y + m_leftEye.y);
			float mouthTopY = (std::min)(m_leftMouth.y, m_rightMouth.y);

			float x1 = eyeMinX - 0.15f * eyeSpan;
			float x2 = eyeMaxX + 0.15f * eyeSpan;
			float y1 = eyeY - 0.10f * eyeSpan;
			float y2 = (std::min)(m_noseTip.y + 0.25f * eyeSpan, mouthTopY - 4.0f);

			if ((x2 - x1) >= 12.0f && (y2 - y1) >= 12.0f) {
				featuresArea = cv::Rect2f(x1, y1, x2 - x1, y2 - y1);
				usedLandmarks = true;
			}
		}

		if (!usedLandmarks) {
			// Rigid upper-central zone (nose bridge / inner eyes; avoids blinking & mouth motion)
			featuresArea = cv::Rect2f(
				trackArea.x + trackArea.width * 0.275f,
				trackArea.y + trackArea.height * 0.22f,
				trackArea.width * 0.45f,
				trackArea.height * 0.40f);
		}

		cv::Rect fRect = ClampRectToImage(featuresArea, image.cols, image.rows);

		if (fRect.width >= 8 && fRect.height >= 8) {
			cv::Mat featImg = m_imgPrev(fRect);
			const double qualityLevel = 0.005;
			const double minDistance = (std::max)(6.0, (double)fRect.width * 0.12);

			m_corners.clear();
			goodFeaturesToTrack(featImg, m_corners, NUM_CORNERS, qualityLevel, minDistance);
			if (!m_corners.empty()) {
				TermCriteria subTerm(TermCriteria::COUNT | TermCriteria::EPS, 20, 0.03);
				cornerSubPix(featImg, m_corners, Size(5, 5), Size(-1, -1), subTerm);
				for (size_t i = 0; i < m_corners.size(); ++i) {
					m_corners[i].x += (float)fRect.x;
					m_corners[i].y += (float)fRect.y;
				}
			}
		}
	}

	if (slog_get_priority() >= SLOG_PRIO_DEBUG) {
		DrawCorners(image, m_corners, cv::Scalar(255, 0, 0));
	}

	// Track corners with multi-scale Pyramid LK + Forward-Backward verification
	cv::Rect roiRect = ClampRectToImage(trackArea, image.cols, image.rows);
	float dx = 0.0f, dy = 0.0f;
	int inliers = 0;

	if (roiRect.width >= 8 && roiRect.height >= 8 && !m_corners.empty()) {
		cv::Mat prevROI = m_imgPrev(roiRect);
		cv::Mat currROI = m_imgCurr(roiRect);

		std::vector<Point2f> roiCorners;
		roiCorners.reserve(m_corners.size());
		for (size_t i = 0; i < m_corners.size(); ++i) {
			float rx = m_corners[i].x - (float)roiRect.x;
			float ry = m_corners[i].y - (float)roiRect.y;
			if (rx >= 0.0f && rx < (float)roiRect.width && ry >= 0.0f && ry < (float)roiRect.height) {
				roiCorners.push_back(Point2f(rx, ry));
			}
		}

		if (!roiCorners.empty()) {
			std::vector<Point2f> fwdCorners, bwdCorners;
			std::vector<uchar> fwdStatus, bwdStatus;
			std::vector<float> fwdErr, bwdErr;
			TermCriteria termcrit(TermCriteria::COUNT | TermCriteria::EPS, 20, 0.03);

			calcOpticalFlowPyrLK(
				prevROI, currROI, roiCorners, fwdCorners, fwdStatus, fwdErr,
				Size(15, 15), 2, termcrit);
			calcOpticalFlowPyrLK(
				currROI, prevROI, fwdCorners, bwdCorners, bwdStatus, bwdErr,
				Size(15, 15), 2, termcrit);

			std::vector<float> candDx, candDy;
			std::vector<Point2f> candPts;
			candDx.reserve(roiCorners.size());
			candDy.reserve(roiCorners.size());
			candPts.reserve(roiCorners.size());

			for (size_t i = 0; i < roiCorners.size(); ++i) {
				if (!fwdStatus[i] || !bwdStatus[i]) continue;
				if (fwdCorners[i].x < 0.0f || fwdCorners[i].x >= (float)roiRect.width ||
					fwdCorners[i].y < 0.0f || fwdCorners[i].y >= (float)roiRect.height) continue;

				float fbErr = (float)std::hypot(
					roiCorners[i].x - bwdCorners[i].x,
					roiCorners[i].y - bwdCorners[i].y);
				if (fbErr >= 1.5f) continue;

				candDx.push_back(roiCorners[i].x - fwdCorners[i].x);
				candDy.push_back(roiCorners[i].y - fwdCorners[i].y);
				candPts.push_back(Point2f(
					fwdCorners[i].x + (float)roiRect.x,
					fwdCorners[i].y + (float)roiRect.y));
			}

			// Median + MAD outlier rejection
			m_corners.clear();
			if (!candDx.empty()) {
				std::vector<float> tmpX = candDx;
				std::vector<float> tmpY = candDy;
				float medX = ComputeMedian(tmpX);
				float medY = ComputeMedian(tmpY);

				std::vector<float> residuals;
				residuals.reserve(candDx.size());
				for (size_t k = 0; k < candDx.size(); ++k) {
					residuals.push_back((float)std::hypot(candDx[k] - medX, candDy[k] - medY));
				}
				std::vector<float> tmpRes = residuals;
				float mad = ComputeMedian(tmpRes);
				float threshold = (std::max)(1.5f, 2.5f * mad);

				for (size_t k = 0; k < candDx.size(); ++k) {
					if (residuals[k] <= threshold) {
						dx += candDx[k];
						dy += candDy[k];
						m_corners.push_back(candPts[k]);
						++inliers;
					}
				}
			}
		}
		else {
			m_corners.clear();
		}
	}
	else {
		m_corners.clear();
	}

	if (inliers > 0) {
		dx /= (float)inliers;
		dy /= (float)inliers;
		xVel = 2.0f * dx;
		yVel = 2.0f * -dy;
	}
	else {
		dx = dy = 0.0f;
		xVel = yVel = 0.0f;
	}

	// Track lost-corner safety so detector can re-acquire if user really leaves
	if (inliers < 5) {
		++m_lowCornersFrames;
		if (m_lowCornersFrames >= 10) {
			m_faceLocked = false;
			m_lowCornersFrames = 0;
		}
	}
	else {
		m_lowCornersFrames = 0;
	}

	// Update tracking area location and shift landmarks
	if (m_trackFace) {
		trackArea.x -= dx;
		trackArea.y -= dy;
		trackArea = ClampRect2fToImage(trackArea, image.cols, image.rows);
		m_lockedFaceBox = trackArea;
		if (m_hasFaceLandmarks) {
			m_rightEye.x -= dx; m_rightEye.y -= dy;
			m_leftEye.x -= dx; m_leftEye.y -= dy;
			m_noseTip.x -= dx; m_noseTip.y -= dy;
			m_rightMouth.x -= dx; m_rightMouth.y -= dy;
			m_leftMouth.x -= dx; m_leftMouth.y -= dy;
		}
	}

	// Update visible tracking area
	m_trackArea.SetSizeImg(image, cvRound(trackArea.width), cvRound(trackArea.height));
	m_trackArea.SetCenterImg(image,
		cvRound(trackArea.x + trackArea.width / 2.0f),
		cvRound(trackArea.y + trackArea.height / 2.0f));

	// Draw inlier corners (and subtle nose-tip anchor when YuNet landmarks are active)
	DrawCorners(image, m_corners, cv::Scalar(0, 255, 0));
	if (m_hasFaceLandmarks) {
		cv::circle(image, m_noseTip, 2, cv::Scalar(255, 220, 0), -1);
	}
}

bool CVisionPipeline::ProcessImage (cv::Mat& image, float& xVel, float& yVel)
{
	try {
		cv::cvtColor(image, m_imgCurr, cv::COLOR_BGR2GRAY);
		
		// Initialize on first frame
		if (m_imgPrev.empty()) {
			m_imgCurr.copyTo(m_imgPrev);
		}
		
		// TODO: fine grained synchronization
		m_imageCopyMutex.Enter();

		NewTracker(image, xVel, yVel);

		// Store current image as previous (gray + BGR color copy for YuNet/SFace)
		cv::swap(m_imgPrev, m_imgCurr);
		image.copyTo(m_imgColorPrev);
		m_imageCopyMutex.Leave();

		// Notifies face detection / enrollment / expression thread when needed
		if (m_trackFace || m_enrollActive || m_expressionManager.IsCustomTrainingActive() || m_expressionManager.GetEnabled()) {
			if (m_trackFace) {
				m_trackArea.SetDegradation(255 - m_trackAreaTimeout.PercentagePassed() * 255 / 100);
			}
			m_condition.Signal();
		}

		if (m_trackFace && m_enableWhenFaceDetected && !IsFaceDetected())
			return false;
		else
			return true;
	}
	catch (const std::exception& e) {
		SLOG_ERR("Exception: %s\n", e.what());
		exit(1);
	}

	return false;
}

enum ECpuValues { LOWEST = 1500, LOW = 800, NORMAL = 400, HIGH = 100, HIGHEST = 0 };

int CVisionPipeline::GetCpuUsage ()
{
	switch (m_threadPeriod)
	{
		case LOWEST:
			return (int) CVisionPipeline::ECpuUsage(CPU_LOWEST);
			break;
		case LOW:
			return (int) CVisionPipeline::ECpuUsage(CPU_LOW);
			break;
		case HIGH:
			return (int) CVisionPipeline::ECpuUsage(CPU_HIGH);
			break;
		case HIGHEST:
			return (int) CVisionPipeline::ECpuUsage(CPU_HIGHEST);
			break;
		default:
			return (int) CVisionPipeline::ECpuUsage(CPU_NORMAL);
			break;
	}
}

void CVisionPipeline::SetCpuUsage (int value)
{
	switch (value)
	{
		case (int) CVisionPipeline::ECpuUsage(CPU_LOWEST):
			SetThreadPeriod(LOWEST);
			break;
		case (int) CVisionPipeline::ECpuUsage(CPU_LOW):
			SetThreadPeriod(LOW);
			break;
		case (int) CVisionPipeline::ECpuUsage(CPU_NORMAL):
			SetThreadPeriod(NORMAL);
			break;
		case (int) CVisionPipeline::ECpuUsage(CPU_HIGH):
			SetThreadPeriod(HIGH);
			break;
		case (int) CVisionPipeline::ECpuUsage(CPU_HIGHEST):
			SetThreadPeriod(HIGHEST);
			break;
	}
}

void CVisionPipeline::SetThreadPeriod (int value)
{
	switch (value)
	{
		case LOWEST:
			m_threadPeriod= LOWEST;
			break;
		case LOW:
			m_threadPeriod= LOW;
			break;
		case HIGH:
			m_threadPeriod= HIGH;
			break;
		case HIGHEST:
			m_threadPeriod= HIGHEST;
			break;
		default:
			m_threadPeriod= NORMAL;
			break;
	}
}

//
// Configuration methods
//
void CVisionPipeline::InitDefaults()
{
	m_trackFace= true;
	m_onlyMyFace= false;
	m_enableWhenFaceDetected= false;
	m_waitTime.SetWaitTimeMs(DEFAULT_FACE_DETECTION_TIMEOUT);
	SetThreadPeriod(CPU_NORMAL);
	m_trackArea.SetSize (DEFAULT_TRACK_AREA_WIDTH_PERCENT, DEFAULT_TRACK_AREA_HEIGHT_PERCENT);
	m_trackArea.SetCenter (DEFAULT_TRACK_AREA_X_CENTER_PERCENT, DEFAULT_TRACK_AREA_Y_CENTER_PERCENT);
	m_expressionManager.InitDefaults();
	
}

void CVisionPipeline::WriteProfileData(wxConfigBase* pConfObj)
{
	float xc, yc, width, height;

	pConfObj->SetPath (_T("motionTracker"));	

	pConfObj->Write(_T("trackFace"), m_trackFace);
	pConfObj->Write(_T("onlyMyFace"), m_onlyMyFace);
	pConfObj->Write(_T("enableWhenFaceDetected"), m_enableWhenFaceDetected);
	pConfObj->Write(_T("locateFaceTimeout"), (int) m_waitTime.GetWaitTimeMs());
	pConfObj->Write(_T("threadPeriod"), (int) m_threadPeriod);

	m_trackArea.GetSize (width, height);
	
	pConfObj->Write (_T("trackAreaWidth"), (double) width);
	pConfObj->Write (_T("trackAreaHeight"), (double) height);

	if (!m_trackFace) {		
		m_trackArea.GetCenter (xc, yc);
		pConfObj->Write (_T("trackAreaCenterX"), (double) xc);
		pConfObj->Write (_T("trackAreaCenterY"), (double) yc);
	}

	pConfObj->SetPath (_T(".."));
	m_expressionManager.WriteProfileData(pConfObj);
}

void CVisionPipeline::ReadProfileData(wxConfigBase* pConfObj)
{
	// Ensure proper default values if read fails
	double	xc= DEFAULT_TRACK_AREA_X_CENTER_PERCENT, 
		yc= DEFAULT_TRACK_AREA_Y_CENTER_PERCENT,
                width= DEFAULT_TRACK_AREA_WIDTH_PERCENT,
		height= DEFAULT_TRACK_AREA_HEIGHT_PERCENT;
				
	int locateFaceTimeout = DEFAULT_FACE_DETECTION_TIMEOUT;
	int threadPeriod = -1;

	pConfObj->SetPath (_T("motionTracker"));
	pConfObj->Read(_T("trackFace"), &m_trackFace);
	pConfObj->Read(_T("onlyMyFace"), &m_onlyMyFace);
	pConfObj->Read(_T("enableWhenFaceDetected"), &m_enableWhenFaceDetected);
	pConfObj->Read(_T("locateFaceTimeout"), &locateFaceTimeout);
	pConfObj->Read (_T("trackAreaWidth"), &width);
	pConfObj->Read (_T("trackAreaHeight"), &height);
	pConfObj->Read (_T("threadPeriod"), &threadPeriod);
	
	SetThreadPeriod(threadPeriod);
	
	m_trackArea.SetSize ((float) width, (float)height);
	m_waitTime.SetWaitTimeMs(locateFaceTimeout);

	if (!m_trackFace) {
		pConfObj->Read (_T("trackAreaCenterX"), &xc);
		pConfObj->Read (_T("trackAreaCenterY"), &yc);

		m_trackArea.SetCenter ((float)xc, (float)yc);		
	}

	pConfObj->SetPath (_T(".."));
	m_expressionManager.ReadProfileData(pConfObj);
}
