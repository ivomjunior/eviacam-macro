/////////////////////////////////////////////////////////////////////////////
// Name:        openvinoengine.cpp
// Purpose:     Intel OpenVINO runtime wrapper (NPU/GPU/CPU) + 52 Blendshapes
// Copyright:   (C) 2026 eViacam fork contributors
//
//  This program is free software: you can redistribute it and/or modify
//  it under the terms of the GNU General Public License as published by
//  the Free Software Foundation, either version 3 of the License, or
//  (at your option) any later version.
/////////////////////////////////////////////////////////////////////////////
#include "openvinoengine.h"
#include "simplelog.h"

#include <opencv2/imgproc.hpp>
#include <wx/filename.h>
#include <wx/intl.h>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>

#ifdef EVIACAM_HAS_OPENVINO

// Exact 146-point subset expected by MediaPipe face_blendshapes.tflite
// (from mediapipe/tasks/cc/vision/face_landmarker/face_blendshapes_graph.cc)
static const int kLandmarksSubsetIdxs[146] = {
	0,   1,   4,   5,   6,   7,   8,  10,  13,  14,  17,  21,  33,  37,  39,
	40,  46,  52,  53,  54,  55,  58,  61,  63,  65,  66,  67,  70,  78,  80,
	81,  82,  84,  87,  88,  91,  93,  95, 103, 105, 107, 109, 127, 132, 133,
	136, 144, 145, 146, 148, 149, 150, 152, 153, 154, 155, 157, 158, 159, 160,
	161, 162, 163, 168, 172, 173, 176, 178, 181, 185, 191, 195, 197, 234, 246,
	249, 251, 263, 267, 269, 270, 276, 282, 283, 284, 285, 288, 291, 293, 295,
	296, 297, 300, 308, 310, 311, 312, 314, 317, 318, 321, 323, 324, 332, 334,
	336, 338, 356, 361, 362, 365, 373, 374, 375, 377, 378, 379, 380, 381, 382,
	384, 385, 386, 387, 388, 389, 390, 397, 398, 400, 402, 405, 409, 415, 454,
	466, 468, 469, 470, 471, 472, 473, 474, 475, 476, 477
};

static bool FileExistsNonEmpty(const std::string& path, std::streamoff minBytes)
{
	if (path.empty()) return false;
	std::ifstream ifs(path.c_str(), std::ios::binary | std::ios::ate);
	if (!ifs.is_open()) return false;
	return ifs.tellg() >= minBytes;
}

static size_t FindOutputIndexByMinSize(const ov::CompiledModel& compiled, size_t minElements)
{
	const auto& outputs = compiled.outputs();
	for (size_t i = 0; i < outputs.size(); ++i) {
		try {
			ov::Shape sh = outputs[i].get_shape();
			size_t total = 1;
			for (size_t d : sh) total *= d;
			if (total >= minElements) return i;
		}
		catch (...) {
		}
	}
	return 0;
}

static size_t FindOutputIndexExact(const ov::CompiledModel& compiled, size_t exactElements)
{
	const auto& outputs = compiled.outputs();
	for (size_t i = 0; i < outputs.size(); ++i) {
		try {
			ov::Shape sh = outputs[i].get_shape();
			size_t total = 1;
			for (size_t d : sh) total *= d;
			if (total == exactElements) return i;
		}
		catch (...) {
		}
	}
	return FindOutputIndexByMinSize(compiled, exactElements);
}

#endif // EVIACAM_HAS_OPENVINO

COpenVinoEngine::COpenVinoEngine()
	: m_preferredDevice(_T("CPU"))
	, m_activeDeviceLabel(_T("CPU"))
	, m_initialized(false)
	, m_ready(false)
#ifdef EVIACAM_HAS_OPENVINO
	, m_landmarksOutIdx(0)
	, m_blendshapesOutIdx(0)
	, m_landmarksNchw(false)
#endif
{
}

COpenVinoEngine::~COpenVinoEngine()
{
}

bool COpenVinoEngine::Initialize(const wxString& cacheDir)
{
	wxCriticalSectionLocker lock(m_cs);
	m_devices.clear();
	m_initialized = true;

#ifdef EVIACAM_HAS_OPENVINO
	try {
		if (!cacheDir.IsEmpty()) {
			if (!wxDirExists(cacheDir)) {
				wxFileName::Mkdir(cacheDir, wxS_DIR_DEFAULT, wxPATH_MKDIR_FULL);
			}
			std::string cacheUtf8(cacheDir.mb_str(wxConvUTF8));
			m_core.set_property(ov::cache_dir(cacheUtf8));
		}

		std::vector<std::string> rawDevices = m_core.get_available_devices();
		bool hasNpu = false;
		bool hasGpu = false;
		bool hasCpu = false;

		std::vector<ComputeDeviceInfo> found;
		for (size_t i = 0; i < rawDevices.size(); ++i) {
			const std::string& dev = rawDevices[i];
			if (dev == "GNA") continue;

			wxString devId = wxString::FromUTF8(dev.c_str());
			wxString fullName;
			try {
				std::string fn = m_core.get_property(dev, ov::device::full_name);
				fullName = wxString::FromUTF8(fn.c_str());
			}
			catch (...) {
				fullName = devId;
			}

			ComputeDeviceInfo info;
			info.id = devId;
			if (dev == "NPU") {
				hasNpu = true;
				info.displayName = wxString::Format(_T("NPU — %s"), fullName.c_str());
			}
			else if (dev.find("GPU") == 0) {
				hasGpu = true;
				info.displayName = wxString::Format(_T("%s — %s"), devId.c_str(), fullName.c_str());
			}
			else if (dev == "CPU") {
				hasCpu = true;
				info.displayName = wxString::Format(_T("CPU — %s"), fullName.c_str());
			}
			else {
				info.displayName = wxString::Format(_T("%s — %s"), devId.c_str(), fullName.c_str());
			}
			found.push_back(info);
			SLOG_INFO("OpenVINO device found: %s (%s)", dev.c_str(), (const char*)fullName.mb_str(wxConvUTF8));
		}

		if (hasNpu || hasGpu) {
			ComputeDeviceInfo autoInfo;
			autoInfo.id = _T("AUTO");
			autoInfo.displayName = _("Automatic (NPU/GPU/CPU)");
			m_devices.push_back(autoInfo);
		}

		// Order nicely: NPU, GPU(s), CPU, others
		for (size_t i = 0; i < found.size(); ++i) {
			if (found[i].id == _T("NPU")) m_devices.push_back(found[i]);
		}
		for (size_t i = 0; i < found.size(); ++i) {
			if (found[i].id.StartsWith(_T("GPU"))) m_devices.push_back(found[i]);
		}
		for (size_t i = 0; i < found.size(); ++i) {
			if (found[i].id == _T("CPU")) m_devices.push_back(found[i]);
		}
		for (size_t i = 0; i < found.size(); ++i) {
			if (found[i].id != _T("NPU") && !found[i].id.StartsWith(_T("GPU")) && found[i].id != _T("CPU"))
				m_devices.push_back(found[i]);
		}

		if (hasNpu) {
			m_preferredDevice = _T("NPU");
		}
		else if (hasGpu) {
			m_preferredDevice = _T("GPU");
		}
		else {
			m_preferredDevice = _T("CPU");
		}

		if (!hasCpu && m_devices.empty()) {
			ComputeDeviceInfo cpu;
			cpu.id = _T("CPU");
			cpu.displayName = _("CPU (OpenCV)");
			m_devices.push_back(cpu);
		}

		m_activeDeviceLabel = m_preferredDevice;
		return true;
	}
	catch (const std::exception& e) {
		SLOG_WARNING("OpenVINO initialization failed: %s", e.what());
	}
	catch (...) {
		SLOG_WARNING("OpenVINO initialization failed with unknown error");
	}
#else
	(void)cacheDir;
#endif

	ComputeDeviceInfo cpu;
	cpu.id = _T("CPU");
	cpu.displayName = _("CPU (OpenCV)");
	m_devices.push_back(cpu);
	m_preferredDevice = _T("CPU");
	m_activeDeviceLabel = _T("CPU");
	return false;
}

std::vector<ComputeDeviceInfo> COpenVinoEngine::GetAvailableDevices() const
{
	wxCriticalSectionLocker lock(m_cs);
	return m_devices;
}

wxString COpenVinoEngine::GetPreferredDevice() const
{
	wxCriticalSectionLocker lock(m_cs);
	return m_preferredDevice;
}

wxString COpenVinoEngine::GetActiveDeviceLabel() const
{
	wxCriticalSectionLocker lock(m_cs);
	return m_activeDeviceLabel;
}

bool COpenVinoEngine::IsReady() const
{
	wxCriticalSectionLocker lock(m_cs);
	return m_ready;
}

#ifdef EVIACAM_HAS_OPENVINO
bool COpenVinoEngine::TryCompileOne(const std::shared_ptr<ov::Model>& model,
	const std::string& device,
	ov::CompiledModel& compiledOut,
	ov::InferRequest& reqOut)
{
	if (!model) return false;
	try {
		ov::CompiledModel compiled = m_core.compile_model(model, device);
		ov::InferRequest req = compiled.create_infer_request();
		compiledOut = compiled;
		reqOut = req;
		return true;
	}
	catch (const std::exception& e) {
		SLOG_WARNING("OpenVINO compile_model failed on %s: %s", device.c_str(), e.what());
		return false;
	}
	catch (...) {
		SLOG_WARNING("OpenVINO compile_model failed on %s (unknown error)", device.c_str());
		return false;
	}
}

bool COpenVinoEngine::CompileModelsLocked(const wxString& requestedDevice)
{
	if (!m_landmarksModel || !m_blendshapesModel) {
		m_ready = false;
		return false;
	}

	std::string reqDev(requestedDevice.mb_str(wxConvUTF8));
	if (reqDev.empty()) reqDev = "CPU";

	std::vector<std::string> candidates;
	candidates.push_back(reqDev);
	if (reqDev == "NPU") {
		candidates.push_back("HETERO:NPU,CPU");
		candidates.push_back("GPU");
		candidates.push_back("CPU");
	}
	else if (reqDev.find("GPU") == 0) {
		candidates.push_back("CPU");
	}
	else if (reqDev == "AUTO") {
		candidates.push_back("CPU");
	}
	else if (reqDev != "CPU") {
		candidates.push_back("CPU");
	}

	bool lmOk = false;
	std::string lmDeviceUsed;
	for (size_t i = 0; i < candidates.size(); ++i) {
		if (TryCompileOne(m_landmarksModel, candidates[i], m_landmarksCompiled, m_landmarksReq)) {
			lmOk = true;
			lmDeviceUsed = candidates[i];
			break;
		}
	}
	if (!lmOk) {
		m_ready = false;
		m_activeDeviceLabel = _T("CPU");
		return false;
	}

	// Detect input layout (NHWC vs NCHW) for landmarks model
	m_landmarksNchw = false;
	try {
		ov::Shape inShape = m_landmarksCompiled.input().get_shape();
		if (inShape.size() == 4 && inShape[1] == 3 && inShape[2] == 256) {
			m_landmarksNchw = true;
		}
	}
	catch (...) {
	}
	m_landmarksOutIdx = FindOutputIndexByMinSize(m_landmarksCompiled, (size_t)kLandmarkCount * 3);

	// Compile lightweight MLP-Mixer blendshape model on same device (fallback CPU independently)
	bool bsOk = TryCompileOne(m_blendshapesModel, lmDeviceUsed, m_blendshapesCompiled, m_blendshapesReq);
	if (!bsOk && lmDeviceUsed != "CPU") {
		bsOk = TryCompileOne(m_blendshapesModel, "CPU", m_blendshapesCompiled, m_blendshapesReq);
	}
	if (!bsOk) {
		m_ready = false;
		m_activeDeviceLabel = _T("CPU");
		return false;
	}
	m_blendshapesOutIdx = FindOutputIndexExact(m_blendshapesCompiled, (size_t)kBlendshapeCount);

	m_activeDeviceLabel = wxString::FromUTF8(lmDeviceUsed.c_str());
	m_ready = true;
	SLOG_INFO("OpenVINO 52-Blendshape pipeline compiled on %s (NCHW=%d)", lmDeviceUsed.c_str(), (int)m_landmarksNchw);
	return true;
}
#endif // EVIACAM_HAS_OPENVINO

bool COpenVinoEngine::LoadBlendshapeModels(const std::string& landmarksTflitePath,
	const std::string& blendshapesTflitePath)
{
#ifdef EVIACAM_HAS_OPENVINO
	if (!FileExistsNonEmpty(landmarksTflitePath, 100000) ||
		!FileExistsNonEmpty(blendshapesTflitePath, 100000)) {
		SLOG_WARNING("MediaPipe blendshape TFLite models not found.");
		return false;
	}

	wxCriticalSectionLocker lock(m_cs);
	try {
		auto lmModel = m_core.read_model(landmarksTflitePath);
		auto bsModel = m_core.read_model(blendshapesTflitePath);
		if (!lmModel || !bsModel) return false;

		// Ensure static batch=1 and f32 tensor interfaces for reliable NPU/GPU compilation
		if (lmModel->input().get_partial_shape().is_dynamic()) {
			ov::PartialShape ps = lmModel->input().get_partial_shape();
			if (ps.rank().is_static() && ps.rank().get_length() == 4) {
				ps[0] = 1;
				lmModel->reshape(ps);
			}
		}
		if (lmModel->input().get_element_type() != ov::element::f32) {
			ov::preprocess::PrePostProcessor ppp(lmModel);
			ppp.input().tensor().set_element_type(ov::element::f32);
			for (size_t i = 0; i < lmModel->outputs().size(); ++i) {
				ppp.output(i).tensor().set_element_type(ov::element::f32);
			}
			lmModel = ppp.build();
		}

		if (bsModel->input().get_partial_shape().is_dynamic()) {
			ov::PartialShape ps = bsModel->input().get_partial_shape();
			if (ps.rank().is_static() && ps.rank().get_length() == 3) {
				ps[0] = 1;
				bsModel->reshape(ps);
			}
		}
		if (bsModel->input().get_element_type() != ov::element::f32) {
			ov::preprocess::PrePostProcessor ppp(bsModel);
			ppp.input().tensor().set_element_type(ov::element::f32);
			for (size_t i = 0; i < bsModel->outputs().size(); ++i) {
				ppp.output(i).tensor().set_element_type(ov::element::f32);
			}
			bsModel = ppp.build();
		}

		m_landmarksModel = lmModel;
		m_blendshapesModel = bsModel;
		return CompileModelsLocked(m_preferredDevice);
	}
	catch (const std::exception& e) {
		SLOG_WARNING("Failed to load MediaPipe TFLite models with OpenVINO: %s", e.what());
		m_ready = false;
		return false;
	}
	catch (...) {
		SLOG_WARNING("Unknown error loading MediaPipe TFLite models with OpenVINO");
		m_ready = false;
		return false;
	}
#else
	(void)landmarksTflitePath;
	(void)blendshapesTflitePath;
	return false;
#endif
}

bool COpenVinoEngine::SetPreferredDevice(const wxString& deviceId)
{
	wxCriticalSectionLocker lock(m_cs);
	wxString target = deviceId.IsEmpty() ? _T("CPU") : deviceId;
	m_preferredDevice = target;

#ifdef EVIACAM_HAS_OPENVINO
	if (m_landmarksModel && m_blendshapesModel) {
		return CompileModelsLocked(target);
	}
	m_activeDeviceLabel = target;
	return true;
#else
	m_activeDeviceLabel = _T("CPU");
	return true;
#endif
}

bool COpenVinoEngine::RunBlendshapes(const cv::Mat& bgrImage, const DetectedFace& face,
	float outBlendshapes[kBlendshapeCount],
	float& outTiltDeg, float& outYawRatio, float& outPitchRatio)
{
	for (int i = 0; i < kBlendshapeCount; ++i) outBlendshapes[i] = 0.0f;
	outTiltDeg = 0.0f;
	outYawRatio = 0.0f;
	outPitchRatio = 0.0f;

#ifdef EVIACAM_HAS_OPENVINO
	if (!face.hasLandmarks || bgrImage.empty() || bgrImage.channels() != 3)
		return false;

	wxCriticalSectionLocker lock(m_cs);
	if (!m_ready) return false;

	try {
		const double pi = 3.14159265358979323846;
		const float tiltDeg = (float)(std::atan2(
			face.leftEye.y - face.rightEye.y,
			face.leftEye.x - face.rightEye.x) * (180.0 / pi));
		outTiltDeg = tiltDeg;

		// Build MediaPipe eye-aligned 1.5x square 256x256 crop
		const float cx = face.box.x + face.box.width * 0.5f;
		const float cy = face.box.y + face.box.height * 0.5f;
		float side = 1.5f * (float)(std::max)(face.box.width, face.box.height);
		if (side < 20.0f) side = 20.0f;

		cv::Mat rotM = cv::getRotationMatrix2D(cv::Point2f(cx, cy), (double)tiltDeg, 256.0 / (double)side);
		rotM.at<double>(0, 2) += 128.0 - (double)cx;
		rotM.at<double>(1, 2) += 128.0 - (double)cy;

		cv::Mat crop256;
		cv::warpAffine(bgrImage, crop256, rotM, cv::Size(256, 256), cv::INTER_LINEAR, cv::BORDER_REPLICATE);

		cv::Mat rgb256, rgbFloat;
		cv::cvtColor(crop256, rgb256, cv::COLOR_BGR2RGB);
		rgb256.convertTo(rgbFloat, CV_32FC3, 1.0 / 255.0);

		ov::Tensor lmIn = m_landmarksReq.get_input_tensor();
		float* inPtr = lmIn.data<float>();
		if (!inPtr) return false;

		if (m_landmarksNchw) {
			const int plane = 256 * 256;
			for (int y = 0; y < 256; ++y) {
				const cv::Vec3f* row = rgbFloat.ptr<cv::Vec3f>(y);
				for (int x = 0; x < 256; ++x) {
					int idx = y * 256 + x;
					inPtr[idx] = row[x][0];
					inPtr[plane + idx] = row[x][1];
					inPtr[2 * plane + idx] = row[x][2];
				}
			}
		}
		else {
			std::memcpy(inPtr, rgbFloat.data, (size_t)256 * 256 * 3 * sizeof(float));
		}

		m_landmarksReq.infer();

		ov::Tensor lmOut = m_landmarksReq.get_output_tensor(m_landmarksOutIdx);
		if (lmOut.get_size() < (size_t)kLandmarkCount * 3) return false;
		const float* lmData = lmOut.data<float>();

		// Check if coordinates are normalized [0..1] or already in [0..256] pixels
		float maxCoord = 0.0f;
		for (int i = 0; i < 468; ++i) {
			float ax = std::fabs(lmData[i * 3 + 0]);
			float ay = std::fabs(lmData[i * 3 + 1]);
			if (ax > maxCoord) maxCoord = ax;
			if (ay > maxCoord) maxCoord = ay;
		}
		const float coordScale = (maxCoord <= 2.0f) ? 256.0f : 1.0f;

		// Extract 146 key landmarks [1, 146, 2] for blendshapes model
		ov::Tensor bsIn = m_blendshapesReq.get_input_tensor();
		if (bsIn.get_size() < 146 * 2) return false;
		float* bsInPtr = bsIn.data<float>();
		for (int i = 0; i < 146; ++i) {
			int idx = kLandmarksSubsetIdxs[i];
			bsInPtr[i * 2 + 0] = lmData[idx * 3 + 0] * coordScale;
			bsInPtr[i * 2 + 1] = lmData[idx * 3 + 1] * coordScale;
		}

		m_blendshapesReq.infer();

		ov::Tensor bsOut = m_blendshapesReq.get_output_tensor(m_blendshapesOutIdx);
		if (bsOut.get_size() < (size_t)kBlendshapeCount) return false;
		const float* bsData = bsOut.data<float>();
		for (int i = 0; i < kBlendshapeCount; ++i) {
			float v = bsData[i];
			if (v < 0.0f) v = 0.0f;
			if (v > 1.0f) v = 1.0f;
			outBlendshapes[i] = v;
		}

		// Head pose ratios from 478 mesh (yaw & pitch)
		const float noseX = lmData[1 * 3 + 0] * coordScale;
		const float noseY = lmData[1 * 3 + 1] * coordScale;
		const float leftCheekX = lmData[234 * 3 + 0] * coordScale;
		const float rightCheekX = lmData[454 * 3 + 0] * coordScale;
		const float cheekSpan = rightCheekX - leftCheekX;
		if (std::fabs(cheekSpan) > 10.0f) {
			outYawRatio = ((noseX - 0.5f * (leftCheekX + rightCheekX)) / (0.5f * cheekSpan));
		}

		const float foreheadY = lmData[10 * 3 + 1] * coordScale;
		const float chinY = lmData[152 * 3 + 1] * coordScale;
		const float faceHeight = chinY - foreheadY;
		if (std::fabs(faceHeight) > 10.0f) {
			outPitchRatio = ((noseY - 0.5f * (foreheadY + chinY)) / (0.5f * faceHeight));
		}
		return true;
	}
	catch (const std::exception& e) {
		SLOG_WARNING("OpenVINO RunBlendshapes error: %s", e.what());
		return false;
	}
	catch (...) {
		SLOG_WARNING("OpenVINO RunBlendshapes unknown error");
		return false;
	}
#else
	(void)bgrImage;
	(void)face;
	return false;
#endif
}
