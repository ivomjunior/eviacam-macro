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
, m_faceLocationStatus(0) // 0 -> none, 1 -> hard lock/re-acquire, 2 -> gentle drift correction
, m_faceLocked(false)
, m_lockedFaceBox()
, m_lastFaceConfirmMs(0)
, m_lowCornersFrames(0)
{
	InitDefaults();

	m_isRunning= false;
	m_trackAreaTimeout.SetWaitTimeMs(COLOR_DEGRADATION_TIME);

	//
	// Load face haarcascade
	// 
	wxString cascadePath (eviacam::GetDataDir() + _T("/haarcascade_frontalface_default.xml"));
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
	
	if (!result) {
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
	if (!m_faceCascade.empty()) {
		m_isRunning= false;
		m_condition.Signal();
		Wait();
	}
}

wxThreadError CVisionPipeline::Create(unsigned int stackSize)
{
	return wxThread::Create (stackSize);
}

// Low-priority secondary thread where face localization occurs
wxThread::ExitCode CVisionPipeline::Entry( )
{
	unsigned long ts1 = 0;
	for (;;) {
		m_condition.WaitTimeout(1000);
		if (!m_isRunning) {
			break;
		}

		unsigned long now = CTimeUtil::GetMiliCount();
		if (now - ts1>= (unsigned long) m_threadPeriod) {
			ts1 = CTimeUtil::GetMiliCount();
			if (m_imgPrev.empty()) continue;
			m_imageCopyMutex.Enter();
			m_imgPrev.copyTo(m_imgThread);
			m_imageCopyMutex.Leave();

			ComputeFaceTrackArea(m_imgThread);
		}
	}
	return 0;
}

void CVisionPipeline::ComputeFaceTrackArea (const cv::Mat& image)
{
	if (!m_trackFace) return;
	if (image.empty() || image.cols < 20 || image.rows < 20) return;

	bool locked = false;
	cv::Rect2f lockedBox;
	unsigned long lastConfirmMs = 0;
	int currentStatus = 0;

	m_imageCopyMutex.Enter();
	locked = m_faceLocked;
	lockedBox = m_lockedFaceBox;
	lastConfirmMs = m_lastFaceConfirmMs;
	currentStatus = m_faceLocationStatus;
	m_imageCopyMutex.Leave();

	if (currentStatus != 0) return; // Pending update not yet consumed by tracker

	const unsigned long nowMs = CTimeUtil::GetMiliCount();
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
		// Rigid upper-central zone (nose bridge / inner eyes; avoids blinking & mouth motion)
		cv::Rect2f featuresArea(
			trackArea.x + trackArea.width * 0.275f,
			trackArea.y + trackArea.height * 0.22f,
			trackArea.width * 0.45f,
			trackArea.height * 0.40f);
		cv::Rect fRect = ClampRectToImage(featuresArea, image.cols, image.rows);

		if (fRect.width >= 8 && fRect.height >= 8) {
			cv::Mat featImg = m_imgPrev(fRect);
			const double qualityLevel = 0.005;
			const double minDistance = 3.0;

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

	// Update tracking area location
	if (m_trackFace) {
		trackArea.x -= dx;
		trackArea.y -= dy;
		trackArea = ClampRect2fToImage(trackArea, image.cols, image.rows);
		m_lockedFaceBox = trackArea;
	}

	// Update visible tracking area
	m_trackArea.SetSizeImg(image, cvRound(trackArea.width), cvRound(trackArea.height));
	m_trackArea.SetCenterImg(image,
		cvRound(trackArea.x + trackArea.width / 2.0f),
		cvRound(trackArea.y + trackArea.height / 2.0f));

	// Draw inlier corners
	DrawCorners(image, m_corners, cv::Scalar(0, 255, 0));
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

		// Store current image as previous
		cv::swap(m_imgPrev, m_imgCurr);
		m_imageCopyMutex.Leave();

		// Notifies face detection thread when needed
		if (m_trackFace) {
			m_trackArea.SetDegradation(255 - m_trackAreaTimeout.PercentagePassed() * 255 / 100);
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
	m_enableWhenFaceDetected= false;
	m_waitTime.SetWaitTimeMs(DEFAULT_FACE_DETECTION_TIMEOUT);
	SetThreadPeriod(CPU_NORMAL);
	m_trackArea.SetSize (DEFAULT_TRACK_AREA_WIDTH_PERCENT, DEFAULT_TRACK_AREA_HEIGHT_PERCENT);
	m_trackArea.SetCenter (DEFAULT_TRACK_AREA_X_CENTER_PERCENT, DEFAULT_TRACK_AREA_Y_CENTER_PERCENT);
	
}

void CVisionPipeline::WriteProfileData(wxConfigBase* pConfObj)
{
	float xc, yc, width, height;

	pConfObj->SetPath (_T("motionTracker"));	

	pConfObj->Write(_T("trackFace"), m_trackFace);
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
}
