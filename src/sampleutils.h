/////////////////////////////////////////////////////////////////////////////
// Name:        sampleutils.h
// Purpose:     Camera preview widget and sample thumbnail helpers
// Copyright:   (C) 2026 eViacam fork contributors
//
//  This program is free software: you can redistribute it and/or modify
//  it under the terms of the GNU General Public License as published by
//  the Free Software Foundation, either version 3 of the License, or
//  (at your option) any later version.
/////////////////////////////////////////////////////////////////////////////
#ifndef SAMPLEUTILS_H
#define SAMPLEUTILS_H

#include <opencv2/core/mat.hpp>
#include <opencv2/core/types.hpp>
#include <wx/bitmap.h>
#include <wx/image.h>
#include <wx/panel.h>
#include <wx/string.h>

namespace sampleutils {

cv::Mat ExtractFaceThumbBgr(const cv::Mat& bgrImage, const cv::Rect& faceBox, int size = 112);
wxImage BgrMatToWxImage(const cv::Mat& bgr);
bool SaveBgrMatPng(const cv::Mat& bgr, const wxString& filePath);
wxBitmap LoadThumbBitmap(const wxString& filePath, int displaySize = 84);
void DeleteAllPngsInDir(const wxString& dirPath);
wxString MakeSafeExprDirName(const wxString& exprName);

wxString GetFacePoseLabel(int index, int totalCount);
wxString GetFacePoseInstruction(int index, int totalCount);
int GetFacePoseGroup(int index, int totalCount);

} // namespace sampleutils

class CameraPreviewPanel : public wxPanel
{
public:
	CameraPreviewPanel(wxWindow* parent, wxWindowID id = wxID_ANY, const wxSize& size = wxSize(320, 240));
	virtual ~CameraPreviewPanel();

	void UpdateFrame(const cv::Mat& bgrFrame, const cv::Rect& faceBox = cv::Rect(), bool hasFace = false);
	void SetCountdown(int seconds);
	void SetOverlayHint(const wxString& hint);
	void TriggerFlash(int durationMs = 220);
	bool IsFlashing() const;

private:
	void OnPaint(wxPaintEvent& event);

	wxBitmap m_frameBmp;
	bool m_hasFrame;
	cv::Rect m_scaledFaceBox;
	bool m_hasFace;
	int m_countdown;
	wxString m_overlayHint;
	unsigned long m_flashUntilMs;
};

#endif // SAMPLEUTILS_H
