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

#ifndef VISIONPIPELINE_H
#define VISIONPIPELINE_H

#include "crvimage.h"
#include "configbase.h"
#include "visiblenormroi.h"
#include "waittime.h"
#include "faceidentity.h"
#include "expressionmanager.h"
#include "opencv2/objdetect/objdetect.hpp"

#include <wx/thread.h>


class CVisionPipeline : public CConfigBase, wxThread
{
public:
	CVisionPipeline (wxThreadKind kind = wxTHREAD_JOINABLE);
	~CVisionPipeline();

	enum ECpuUsage { 
        CPU_LOWEST= 0, 
        CPU_LOW, 
        CPU_NORMAL, 
        CPU_HIGH, 
        CPU_HIGHEST
    };

	// Thread entry point
	virtual wxThread::ExitCode Entry();
	virtual wxThreadError Create(unsigned int stackSize = 0);

	bool ProcessImage (cv::Mat& image, float& xVel, float& yVel);

	bool GetTrackFace () const { return m_trackFace; }
	void SetTrackFace (bool state) { m_trackFace= state; }
	
	bool GetEnableWhenFaceDetected () const { return m_enableWhenFaceDetected; }
	void SetEnableWhenFaceDetected (bool state) { m_enableWhenFaceDetected= state; }

	bool IsFaceDetected () const;

	unsigned int GetTimeout () const { return (unsigned int) (m_waitTime.GetWaitTimeMs()/1000); }
	void SetTimeout (unsigned int timeout) { m_waitTime.SetWaitTimeMs(timeout*1000); }
	
	void SetDegradation (int value) { m_trackArea.SetDegradation(value); }

	int GetCpuUsage ();
	void SetCpuUsage (int value);

	bool IsTrackFaceAllowed () { return (!m_faceCascade.empty() || m_faceIdentity.HasDetector()); }

	bool IsFaceIdentityAvailable () const { return m_faceIdentity.HasDetector() && m_faceIdentity.HasRecognizer(); }
	bool IsYuNetActive () const { return m_faceIdentity.HasDetector(); }
	bool GetOnlyMyFace () const { return m_onlyMyFace; }
	void SetOnlyMyFace (bool state);
	size_t GetEnrolledFaceCount () const;
	bool HasEnrolledFaceProfile () const;
	void ClearEnrolledFaceProfile ();
	bool StartFaceEnrollment (int targetSamples = 20);
	void CancelFaceEnrollment ();
	void GetFaceEnrollmentProgress (bool& active, int& captured, int& target, bool& completed, bool& faceVisible) const;

	// Interactive photo capture & sample management (for face & expressions)
	void SetCaptureModeActive (bool active);
	bool GetLatestCameraFrame (cv::Mat& bgrOut) const;
	bool CaptureFaceSampleNow (cv::Mat& outEmbedding, cv::Mat& outThumbBgr, cv::Rect& outFaceBox);
	bool CaptureExpressionSampleNow (cv::Mat& outFeature, cv::Mat& outThumbBgr, cv::Rect& outFaceBox);
	wxString GetFaceSamplesDir () const;
	wxString GetFaceSampleThumbPath (size_t index) const;
	bool CommitEnrolledFaceSamples (const std::vector<cv::Mat>& embeddings, const std::vector<cv::Mat>& thumbsBgr);
	bool ReplaceEnrolledFaceSamples (const std::vector<size_t>& indices,
		const std::vector<cv::Mat>& newEmbeddings, const std::vector<cv::Mat>& newThumbsBgr);

	CExpressionManager& GetExpressionManager () { return m_expressionManager; }
	void Stop ();

	CVisibleNormROI* GetTrackAreaControl () { return &m_trackArea; }

	// Configuration methods
	virtual void InitDefaults();
	virtual void WriteProfileData(wxConfigBase* pConfObj);
	virtual void ReadProfileData(wxConfigBase* pConfObj);

private:
	CVisibleNormROI m_trackArea;

	bool m_trackFace;
	bool m_enableWhenFaceDetected;
	bool m_isRunning;

	CWaitTime m_waitTime;
	CWaitTime m_trackAreaTimeout;
		
	cv::Mat m_imgThread;
	cv::Mat m_imgPrev, m_imgCurr;
	cv::Mat m_imgColorPrev;

	cv::CascadeClassifier m_faceCascade;
	CFaceIdentity m_faceIdentity;
	CExpressionManager m_expressionManager;
	int m_threadPeriod;

	mutable wxCriticalSection m_imageCopyMutex;
	mutable wxCriticalSection m_aiMutex;
	wxMutex m_mutex;
	wxCondition m_condition;

	// Exclusive capture mode flag (pauses background AI while dialogs capture photos)
	bool m_captureModeActive;

	// Face location detection & identity lock
	cv::Rect m_faceLocation;
	int m_faceLocationStatus; // 0 -> none, 1 -> hard lock/re-acquire, 2 -> gentle drift correction
	bool m_faceLocked;
	cv::Rect2f m_lockedFaceBox;
	unsigned long m_lastFaceConfirmMs;
	int m_lowCornersFrames;
	bool m_onlyMyFace;
	unsigned long m_lastIdentityVerifyMs;

	// Facial landmarks from YuNet (nose-bridge anchor)
	bool m_hasFaceLandmarks;
	cv::Point2f m_rightEye;
	cv::Point2f m_leftEye;
	cv::Point2f m_noseTip;
	cv::Point2f m_rightMouth;
	cv::Point2f m_leftMouth;

	// Face enrollment state (protected by m_imageCopyMutex)
	bool m_enrollActive;
	bool m_enrollCompleted;
	bool m_enrollFaceVisible;
	int m_enrollTarget;
	std::vector<cv::Mat> m_enrollSamples;
	unsigned long m_lastEnrollSampleMs;

	enum { NUM_CORNERS = 28, MIN_CORNERS = 12 };
    std::vector<cv::Point2f> m_corners;

	int PreprocessImage ();
	void ComputeFaceTrackArea (const cv::Mat& colorImage);
	void ProcessFaceEnrollmentFrame (const cv::Mat& colorImage);
	void ProcessExpressionTrainingFrame (const cv::Mat& colorImage);
	void SetThreadPeriod (int value);
	void NewTracker(cv::Mat &image, float &xVel, float &yVel);
	wxString GetFaceProfilePath() const;
	wxString GetCustomExpressionsPath() const;
};

#endif
