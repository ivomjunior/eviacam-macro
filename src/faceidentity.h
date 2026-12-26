/////////////////////////////////////////////////////////////////////////////
// Name:        faceidentity.h
// Purpose:     YuNet face detection and SFace identity recognition (OpenCV DNN)
// Copyright:   (C) 2026 eViacam fork contributors
//
//  This program is free software: you can redistribute it and/or modify
//  it under the terms of the GNU General Public License as published by
//  the Free Software Foundation, either version 3 of the License, or
//  (at your option) any later version.
/////////////////////////////////////////////////////////////////////////////
#ifndef FACEIDENTITY_H
#define FACEIDENTITY_H

#include <opencv2/core/mat.hpp>
#include <opencv2/core/types.hpp>
#include <opencv2/core/version.hpp>
#include <string>
#include <vector>

#if (CV_VERSION_MAJOR > 4) || (CV_VERSION_MAJOR == 4 && CV_VERSION_MINOR >= 6)
#define EVIACAM_HAS_DNN_FACE 1
#include <opencv2/objdetect/face.hpp>
#else
#define EVIACAM_HAS_DNN_FACE 0
#endif

struct DetectedFace {
	cv::Rect box;
	cv::Point2f rightEye;
	cv::Point2f leftEye;
	cv::Point2f noseTip;
	cv::Point2f rightMouth;
	cv::Point2f leftMouth;
	bool hasLandmarks;
	float detScore;
	float identityScore;
	cv::Mat rawRow;

	DetectedFace()
		: hasLandmarks(false)
		, detScore(0.0f)
		, identityScore(-1.0f)
	{
	}
};

class CFaceIdentity {
public:
	CFaceIdentity();
	~CFaceIdentity();

	bool LoadModels(const std::string& yunetPath, const std::string& sfacePath);

	bool HasDetector() const;
	bool HasRecognizer() const;

	bool DetectFaces(const cv::Mat& bgrImage, std::vector<DetectedFace>& outFaces);
	bool ExtractEmbedding(const cv::Mat& bgrImage, const DetectedFace& face, cv::Mat& outEmbedding);

	float MatchEmbedding(const cv::Mat& embedding) const;
	bool IsMyFace(const cv::Mat& embedding, float* outScore = NULL) const;

	void SetMatchThreshold(float thresh) { m_matchThreshold = thresh; }
	float GetMatchThreshold() const { return m_matchThreshold; }

	void SetEnrolledEmbeddings(const std::vector<cv::Mat>& embeddings);
	std::vector<cv::Mat> GetEnrolledEmbeddingsCopy() const;
	void ClearEnrolled();
	size_t GetEnrolledCount() const { return m_enrolled.size(); }
	bool HasEnrolledProfile() const { return !m_enrolled.empty(); }

	bool SaveProfile(const std::string& filePath) const;
	bool LoadProfile(const std::string& filePath);

private:
#if EVIACAM_HAS_DNN_FACE
	cv::Ptr<cv::FaceDetectorYN> m_detector;
	cv::Ptr<cv::FaceRecognizerSF> m_recognizer;
#endif
	cv::Size m_inputSize;
	std::vector<cv::Mat> m_enrolled;
	float m_matchThreshold;
};

#endif // FACEIDENTITY_H
