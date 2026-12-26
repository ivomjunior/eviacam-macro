/////////////////////////////////////////////////////////////////////////////
// Name:        openvinoengine.h
// Purpose:     Intel OpenVINO runtime wrapper (NPU/GPU/CPU) + 52 Blendshapes
// Copyright:   (C) 2026 eViacam fork contributors
//
//  This program is free software: you can redistribute it and/or modify
//  it under the terms of the GNU General Public License as published by
//  the Free Software Foundation, either version 3 of the License, or
//  (at your option) any later version.
/////////////////////////////////////////////////////////////////////////////
#ifndef OPENVINOENGINE_H
#define OPENVINOENGINE_H

#include "faceidentity.h"

#include <opencv2/core/mat.hpp>
#include <wx/string.h>
#include <wx/thread.h>
#include <string>
#include <vector>

#ifdef EVIACAM_HAS_OPENVINO
#include <openvino/openvino.hpp>
#endif

struct ComputeDeviceInfo {
	wxString id;
	wxString displayName;
};

class COpenVinoEngine {
public:
	static const int kBlendshapeCount = 52;
	static const int kLandmarkCount = 478;

	COpenVinoEngine();
	~COpenVinoEngine();

	bool Initialize(const wxString& cacheDir);
	bool LoadBlendshapeModels(const std::string& landmarksTflitePath,
		const std::string& blendshapesTflitePath);

	std::vector<ComputeDeviceInfo> GetAvailableDevices() const;
	wxString GetPreferredDevice() const;
	wxString GetActiveDeviceLabel() const;
	bool SetPreferredDevice(const wxString& deviceId);

	bool IsReady() const;
	bool RunBlendshapes(const cv::Mat& bgrImage, const DetectedFace& face,
		float outBlendshapes[kBlendshapeCount],
		float& outTiltDeg, float& outYawRatio, float& outPitchRatio);

private:
#ifdef EVIACAM_HAS_OPENVINO
	bool CompileModelsLocked(const wxString& requestedDevice);
	bool TryCompileOne(const std::shared_ptr<ov::Model>& model,
		const std::string& device,
		ov::CompiledModel& compiledOut,
		ov::InferRequest& reqOut);
#endif

	mutable wxCriticalSection m_cs;
	std::vector<ComputeDeviceInfo> m_devices;
	wxString m_preferredDevice;
	wxString m_activeDeviceLabel;
	bool m_initialized;
	bool m_ready;

#ifdef EVIACAM_HAS_OPENVINO
	ov::Core m_core;
	std::shared_ptr<ov::Model> m_landmarksModel;
	std::shared_ptr<ov::Model> m_blendshapesModel;
	ov::CompiledModel m_landmarksCompiled;
	ov::CompiledModel m_blendshapesCompiled;
	ov::InferRequest m_landmarksReq;
	ov::InferRequest m_blendshapesReq;
	size_t m_landmarksOutIdx;
	size_t m_blendshapesOutIdx;
	bool m_landmarksNchw;
#endif
};

#endif // OPENVINOENGINE_H
