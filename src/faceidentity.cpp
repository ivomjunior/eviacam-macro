/////////////////////////////////////////////////////////////////////////////
// Name:        faceidentity.cpp
// Purpose:     YuNet face detection and SFace identity recognition (OpenCV DNN)
// Copyright:   (C) 2026 eViacam fork contributors
//
//  This program is free software: you can redistribute it and/or modify
//  it under the terms of the GNU General Public License as published by
//  the Free Software Foundation, either version 3 of the License, or
//  (at your option) any later version.
/////////////////////////////////////////////////////////////////////////////
#include "faceidentity.h"
#include "simplelog.h"

#include <opencv2/core/persistence.hpp>
#include <algorithm>
#include <fstream>
#include <cmath>

static bool CheckModelFile(const std::string& path, std::streamoff minBytes)
{
	if (path.empty()) return false;
	std::ifstream ifs(path.c_str(), std::ios::binary | std::ios::ate);
	if (!ifs.is_open()) return false;
	std::streamoff size = ifs.tellg();
	return size >= minBytes;
}

CFaceIdentity::CFaceIdentity()
	: m_inputSize(0, 0)
	, m_matchThreshold(0.363f)
{
}

CFaceIdentity::~CFaceIdentity()
{
}

bool CFaceIdentity::LoadModels(const std::string& yunetPath, const std::string& sfacePath)
{
#if EVIACAM_HAS_DNN_FACE
	bool detOk = false;
	bool recOk = false;

	if (CheckModelFile(yunetPath, 10000)) {
		try {
			m_detector = cv::FaceDetectorYN::create(
				yunetPath,
				"",
				cv::Size(320, 240),
				0.70f,
				0.30f,
				50);
			if (!m_detector.empty()) {
				m_inputSize = cv::Size(320, 240);
				detOk = true;
				SLOG_INFO("YuNet detector loaded: %s", yunetPath.c_str());
			}
		}
		catch (const cv::Exception& e) {
			SLOG_WARNING("Failed to load YuNet model (%s): %s", yunetPath.c_str(), e.what());
			m_detector.release();
		}
		catch (...) {
			SLOG_WARNING("Unknown error loading YuNet model: %s", yunetPath.c_str());
			m_detector.release();
		}
	}

	if (CheckModelFile(sfacePath, 1000000)) {
		try {
			m_recognizer = cv::FaceRecognizerSF::create(sfacePath, "");
			if (!m_recognizer.empty()) {
				recOk = true;
				SLOG_INFO("SFace recognizer loaded: %s", sfacePath.c_str());
			}
		}
		catch (const cv::Exception& e) {
			SLOG_WARNING("Failed to load SFace model (%s): %s", sfacePath.c_str(), e.what());
			m_recognizer.release();
		}
		catch (...) {
			SLOG_WARNING("Unknown error loading SFace model: %s", sfacePath.c_str());
			m_recognizer.release();
		}
	}

	return detOk || recOk;
#else
	(void)yunetPath;
	(void)sfacePath;
	return false;
#endif
}

bool CFaceIdentity::HasDetector() const
{
#if EVIACAM_HAS_DNN_FACE
	return !m_detector.empty();
#else
	return false;
#endif
}

bool CFaceIdentity::HasRecognizer() const
{
#if EVIACAM_HAS_DNN_FACE
	return !m_recognizer.empty();
#else
	return false;
#endif
}

bool CFaceIdentity::DetectFaces(const cv::Mat& bgrImage, std::vector<DetectedFace>& outFaces)
{
	outFaces.clear();
#if EVIACAM_HAS_DNN_FACE
	if (m_detector.empty() || bgrImage.empty() || bgrImage.channels() != 3)
		return false;

	try {
		cv::Size sz = bgrImage.size();
		if (m_inputSize != sz) {
			m_detector->setInputSize(sz);
			m_inputSize = sz;
		}

		cv::Mat faces;
		m_detector->detect(bgrImage, faces);
		if (faces.empty() || faces.cols < 15)
			return false;

		for (int i = 0; i < faces.rows; ++i) {
			const float score = faces.at<float>(i, 14);
			if (score < 0.70f) continue;

			float fx = faces.at<float>(i, 0);
			float fy = faces.at<float>(i, 1);
			float fw = faces.at<float>(i, 2);
			float fh = faces.at<float>(i, 3);
			if (fw < 35.0f || fh < 35.0f) continue;

			int x1 = (std::max)(0, (int)std::floor(fx));
			int y1 = (std::max)(0, (int)std::floor(fy));
			int x2 = (std::min)(bgrImage.cols, (int)std::ceil(fx + fw));
			int y2 = (std::min)(bgrImage.rows, (int)std::ceil(fy + fh));
			if (x2 - x1 < 20 || y2 - y1 < 20) continue;

			DetectedFace df;
			df.box = cv::Rect(x1, y1, x2 - x1, y2 - y1);
			df.rightEye = cv::Point2f(faces.at<float>(i, 4), faces.at<float>(i, 5));
			df.leftEye = cv::Point2f(faces.at<float>(i, 6), faces.at<float>(i, 7));
			df.noseTip = cv::Point2f(faces.at<float>(i, 8), faces.at<float>(i, 9));
			df.rightMouth = cv::Point2f(faces.at<float>(i, 10), faces.at<float>(i, 11));
			df.leftMouth = cv::Point2f(faces.at<float>(i, 12), faces.at<float>(i, 13));
			df.hasLandmarks = true;
			df.detScore = score;
			df.identityScore = -1.0f;
			df.rawRow = faces.row(i).clone();
			outFaces.push_back(df);
		}
		return !outFaces.empty();
	}
	catch (const cv::Exception& e) {
		SLOG_WARNING("YuNet detect error: %s", e.what());
		return false;
	}
#else
	(void)bgrImage;
	return false;
#endif
}

bool CFaceIdentity::ExtractEmbedding(const cv::Mat& bgrImage, const DetectedFace& face, cv::Mat& outEmbedding)
{
#if EVIACAM_HAS_DNN_FACE
	if (m_recognizer.empty() || bgrImage.empty() || bgrImage.channels() != 3 || face.rawRow.empty())
		return false;

	try {
		cv::Mat aligned;
		m_recognizer->alignCrop(bgrImage, face.rawRow, aligned);
		if (aligned.empty()) return false;

		cv::Mat feat;
		m_recognizer->feature(aligned, feat);
		if (feat.empty()) return false;

		// Must clone because OpenCV reuses its internal DNN output buffer
		outEmbedding = feat.clone();
		return true;
	}
	catch (const cv::Exception& e) {
		SLOG_WARNING("SFace feature extraction error: %s", e.what());
		return false;
	}
#else
	(void)bgrImage;
	(void)face;
	(void)outEmbedding;
	return false;
#endif
}

float CFaceIdentity::MatchEmbedding(const cv::Mat& embedding) const
{
#if EVIACAM_HAS_DNN_FACE
	if (m_recognizer.empty() || embedding.empty() || m_enrolled.empty())
		return -1.0f;

	float bestScore = -1.0f;
	try {
		for (size_t i = 0; i < m_enrolled.size(); ++i) {
			if (m_enrolled[i].empty()) continue;
			double score = m_recognizer->match(embedding, m_enrolled[i], cv::FaceRecognizerSF::FR_COSINE);
			if ((float)score > bestScore) {
				bestScore = (float)score;
			}
		}
	}
	catch (const cv::Exception& e) {
		SLOG_WARNING("SFace match error: %s", e.what());
		return -1.0f;
	}
	return bestScore;
#else
	(void)embedding;
	return -1.0f;
#endif
}

bool CFaceIdentity::IsMyFace(const cv::Mat& embedding, float* outScore) const
{
	float score = MatchEmbedding(embedding);
	if (outScore) *outScore = score;
	return score >= m_matchThreshold;
}

void CFaceIdentity::SetEnrolledEmbeddings(const std::vector<cv::Mat>& embeddings)
{
	m_enrolled.clear();
	m_enrolled.reserve(embeddings.size());
	for (size_t i = 0; i < embeddings.size(); ++i) {
		if (!embeddings[i].empty()) {
			m_enrolled.push_back(embeddings[i].clone());
		}
	}
}

std::vector<cv::Mat> CFaceIdentity::GetEnrolledEmbeddingsCopy() const
{
	std::vector<cv::Mat> copy;
	copy.reserve(m_enrolled.size());
	for (size_t i = 0; i < m_enrolled.size(); ++i) {
		copy.push_back(m_enrolled[i].clone());
	}
	return copy;
}

void CFaceIdentity::ClearEnrolled()
{
	m_enrolled.clear();
}

bool CFaceIdentity::SaveProfile(const std::string& filePath) const
{
	if (filePath.empty() || m_enrolled.empty()) return false;

	try {
		int cols = m_enrolled[0].cols;
		int type = m_enrolled[0].type();
		int validRows = 0;
		for (size_t i = 0; i < m_enrolled.size(); ++i) {
			if (!m_enrolled[i].empty() && m_enrolled[i].rows == 1 && m_enrolled[i].cols == cols && m_enrolled[i].type() == type)
				++validRows;
		}
		if (validRows == 0) return false;

		cv::Mat stacked(validRows, cols, type);
		int r = 0;
		for (size_t i = 0; i < m_enrolled.size(); ++i) {
			if (!m_enrolled[i].empty() && m_enrolled[i].rows == 1 && m_enrolled[i].cols == cols && m_enrolled[i].type() == type) {
				m_enrolled[i].copyTo(stacked.row(r));
				++r;
			}
		}

		cv::FileStorage fs(filePath, cv::FileStorage::WRITE);
		if (!fs.isOpened()) return false;
		fs << "embeddings" << stacked;
		fs.release();
		return true;
	}
	catch (const cv::Exception& e) {
		SLOG_WARNING("Failed to save face profile (%s): %s", filePath.c_str(), e.what());
		return false;
	}
}

bool CFaceIdentity::LoadProfile(const std::string& filePath)
{
	if (filePath.empty()) return false;

	std::ifstream ifs(filePath.c_str(), std::ios::binary);
	if (!ifs.is_open()) return false;
	ifs.close();

	try {
		cv::FileStorage fs(filePath, cv::FileStorage::READ);
		if (!fs.isOpened()) return false;

		cv::Mat stacked;
		fs["embeddings"] >> stacked;
		fs.release();

		if (stacked.empty() || stacked.type() != CV_32F || stacked.cols < 16)
			return false;

		m_enrolled.clear();
		m_enrolled.reserve((size_t)stacked.rows);
		for (int i = 0; i < stacked.rows; ++i) {
			m_enrolled.push_back(stacked.row(i).clone());
		}
		SLOG_INFO("Loaded face profile with %d samples from %s", (int)m_enrolled.size(), filePath.c_str());
		return !m_enrolled.empty();
	}
	catch (const cv::Exception& e) {
		SLOG_WARNING("Failed to load face profile (%s): %s", filePath.c_str(), e.what());
		return false;
	}
}
