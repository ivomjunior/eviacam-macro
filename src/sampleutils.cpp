/////////////////////////////////////////////////////////////////////////////
// Name:        sampleutils.cpp
// Purpose:     Camera preview widget and sample thumbnail helpers
// Copyright:   (C) 2026 eViacam fork contributors
//
//  This program is free software: you can redistribute it and/or modify
//  it under the terms of the GNU General Public License as published by
//  the Free Software Foundation, either version 3 of the License, or
//  (at your option) any later version.
/////////////////////////////////////////////////////////////////////////////
#include "sampleutils.h"
#include "timeutil.h"

#include <opencv2/imgproc.hpp>
#include <wx/dcbuffer.h>
#include <wx/dcmemory.h>
#include <wx/dir.h>
#include <wx/filename.h>
#include <wx/intl.h>
#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>

namespace sampleutils {

cv::Mat ExtractFaceThumbBgr(const cv::Mat& bgrImage, const cv::Rect& faceBox, int size)
{
	if (bgrImage.empty() || bgrImage.channels() != 3 || size <= 0)
		return cv::Mat();

	int side = (std::max)(faceBox.width, faceBox.height);
	if (side < 20) side = (std::min)(bgrImage.cols, bgrImage.rows) / 2;
	int paddedSide = (int)(side * 1.50f);
	if (paddedSide < 20) paddedSide = 20;

	int cx = faceBox.x + faceBox.width / 2;
	int cy = faceBox.y + faceBox.height / 2;
	int x1 = cx - paddedSide / 2;
	int y1 = cy - paddedSide / 2;
	int x2 = x1 + paddedSide;
	int y2 = y1 + paddedSide;

	if (x1 < 0) { x2 = (std::min)(bgrImage.cols, x2 - x1); x1 = 0; }
	if (y1 < 0) { y2 = (std::min)(bgrImage.rows, y2 - y1); y1 = 0; }
	if (x2 > bgrImage.cols) { x1 = (std::max)(0, x1 - (x2 - bgrImage.cols)); x2 = bgrImage.cols; }
	if (y2 > bgrImage.rows) { y1 = (std::max)(0, y1 - (y2 - bgrImage.rows)); y2 = bgrImage.rows; }

	if (x2 <= x1 || y2 <= y1)
		return cv::Mat();

	cv::Mat crop = bgrImage(cv::Rect(x1, y1, x2 - x1, y2 - y1));
	cv::Mat thumb;
	cv::resize(crop, thumb, cv::Size(size, size), 0, 0, cv::INTER_AREA);
	return thumb;
}

wxImage BgrMatToWxImage(const cv::Mat& bgr)
{
	if (bgr.empty() || bgr.channels() != 3 || bgr.type() != CV_8UC3)
		return wxImage();

	cv::Mat rgb;
	cv::cvtColor(bgr, rgb, cv::COLOR_BGR2RGB);
	if (!rgb.isContinuous()) rgb = rgb.clone();

	const size_t bytes = (size_t)rgb.cols * (size_t)rgb.rows * 3;
	unsigned char* data = (unsigned char*)std::malloc(bytes);
	if (!data) return wxImage();
	std::memcpy(data, rgb.data, bytes);

	// wxImage takes ownership of data and frees it with free()
	return wxImage(rgb.cols, rgb.rows, data, false);
}

bool SaveBgrMatPng(const cv::Mat& bgr, const wxString& filePath)
{
	if (bgr.empty() || filePath.IsEmpty()) return false;
	wxFileName fn(filePath);
	wxString dir = fn.GetPath();
	if (!dir.IsEmpty() && !wxDirExists(dir)) {
		wxFileName::Mkdir(dir, wxS_DIR_DEFAULT, wxPATH_MKDIR_FULL);
	}
	wxImage img = BgrMatToWxImage(bgr);
	if (!img.IsOk()) return false;
	return img.SaveFile(filePath, wxBITMAP_TYPE_PNG);
}

wxBitmap LoadThumbBitmap(const wxString& filePath, int displaySize)
{
	if (!filePath.IsEmpty() && wxFileName::FileExists(filePath)) {
		wxImage img;
		if (img.LoadFile(filePath, wxBITMAP_TYPE_PNG) && img.IsOk()) {
			if (img.GetWidth() != displaySize || img.GetHeight() != displaySize) {
				img.Rescale(displaySize, displaySize, wxIMAGE_QUALITY_HIGH);
			}
			return wxBitmap(img);
		}
	}

	wxBitmap placeholder(displaySize, displaySize);
	wxMemoryDC dc(placeholder);
	dc.SetBackground(wxBrush(wxColour(65, 65, 65)));
	dc.Clear();
	dc.SetTextForeground(wxColour(200, 200, 200));
	wxString q = _T("?");
	wxCoord tw = 0, th = 0;
	dc.GetTextExtent(q, &tw, &th);
	dc.DrawText(q, (displaySize - tw) / 2, (displaySize - th) / 2);
	dc.SelectObject(wxNullBitmap);
	return placeholder;
}

void DeleteAllPngsInDir(const wxString& dirPath)
{
	if (dirPath.IsEmpty() || !wxDirExists(dirPath)) return;
	wxArrayString files;
	wxDir::GetAllFiles(dirPath, &files, _T("*.png"), wxDIR_FILES);
	for (size_t i = 0; i < files.GetCount(); ++i) {
		wxRemoveFile(files[i]);
	}
}

wxString MakeSafeExprDirName(const wxString& exprName)
{
	wxString lower = exprName.Lower();
	wxCharBuffer utf8 = lower.mb_str(wxConvUTF8);
	const char* p = utf8.data();
	uint64_t h = 14695981039346656037ULL;
	if (p) {
		while (*p) {
			h ^= (unsigned char)(*p);
			h *= 1099511628211ULL;
			++p;
		}
	}
	return wxString::Format(_T("expr_%016llx"), (unsigned long long)h);
}

int GetFacePoseGroup(int index, int totalCount)
{
	if (totalCount <= 0) return 0;
	int g = (index * 5) / totalCount;
	if (g < 0) g = 0;
	if (g > 4) g = 4;
	return g;
}

wxString GetFacePoseLabel(int index, int totalCount)
{
	switch (GetFacePoseGroup(index, totalCount)) {
	case 0: return _("Front");
	case 1: return _("Left");
	case 2: return _("Right");
	case 3: return _("Up");
	case 4: return _("Down");
	default: return _("Front");
	}
}

wxString GetFacePoseInstruction(int index, int totalCount)
{
	switch (GetFacePoseGroup(index, totalCount)) {
	case 0: return _("Look straight ahead (normal position)");
	case 1: return _("Turn your head slightly to the LEFT");
	case 2: return _("Turn your head slightly to the RIGHT");
	case 3: return _("Tilt your head slightly UP");
	case 4: return _("Tilt your head slightly DOWN");
	default: return _("Look straight ahead (normal position)");
	}
}

} // namespace sampleutils

CameraPreviewPanel::CameraPreviewPanel(wxWindow* parent, wxWindowID id, const wxSize& size)
	: wxPanel(parent, id, wxDefaultPosition, size, wxBORDER_SIMPLE)
	, m_hasFrame(false)
	, m_hasFace(false)
	, m_countdown(0)
	, m_flashUntilMs(0)
{
	SetMinSize(size);
	SetBackgroundStyle(wxBG_STYLE_PAINT);
	Bind(wxEVT_PAINT, &CameraPreviewPanel::OnPaint, this);
}

CameraPreviewPanel::~CameraPreviewPanel()
{
}

void CameraPreviewPanel::UpdateFrame(const cv::Mat& bgrFrame, const cv::Rect& faceBox, bool hasFace)
{
	if (bgrFrame.empty() || bgrFrame.channels() != 3) {
		Refresh(false);
		return;
	}

	const wxSize sz = GetClientSize();
	const int pw = (sz.x > 0) ? sz.x : 320;
	const int ph = (sz.y > 0) ? sz.y : 240;

	const double scaleX = (double)pw / (double)bgrFrame.cols;
	const double scaleY = (double)ph / (double)bgrFrame.rows;
	const double scale = (std::min)(scaleX, scaleY);
	const int dw = (std::max)(1, (int)(bgrFrame.cols * scale + 0.5));
	const int dh = (std::max)(1, (int)(bgrFrame.rows * scale + 0.5));
	const int ox = (pw - dw) / 2;
	const int oy = (ph - dh) / 2;

	cv::Mat resized;
	cv::resize(bgrFrame, resized, cv::Size(dw, dh), 0, 0, cv::INTER_LINEAR);
	wxImage img = sampleutils::BgrMatToWxImage(resized);
	if (img.IsOk()) {
		m_frameBmp = wxBitmap(img);
		m_hasFrame = true;
	}

	if (hasFace && faceBox.width > 0 && faceBox.height > 0) {
		m_scaledFaceBox = cv::Rect(
			ox + (int)(faceBox.x * scale),
			oy + (int)(faceBox.y * scale),
			(int)(faceBox.width * scale),
			(int)(faceBox.height * scale));
		m_hasFace = true;
	}
	else {
		m_hasFace = false;
	}

	Refresh(false);
}

void CameraPreviewPanel::SetCountdown(int seconds)
{
	if (m_countdown != seconds) {
		m_countdown = seconds;
		Refresh(false);
	}
}

void CameraPreviewPanel::SetOverlayHint(const wxString& hint)
{
	if (m_overlayHint != hint) {
		m_overlayHint = hint;
		Refresh(false);
	}
}

void CameraPreviewPanel::TriggerFlash(int durationMs)
{
	if (durationMs < 80) durationMs = 80;
	m_flashUntilMs = CTimeUtil::GetMiliCount() + (unsigned long)durationMs;
	Refresh(false);
	Update();
}

bool CameraPreviewPanel::IsFlashing() const
{
	return CTimeUtil::GetMiliCount() < m_flashUntilMs;
}

void CameraPreviewPanel::OnPaint(wxPaintEvent& WXUNUSED(event))
{
	wxAutoBufferedPaintDC dc(this);
	const wxSize sz = GetClientSize();
	const int pw = sz.x;
	const int ph = sz.y;

	if (IsFlashing()) {
		dc.SetBrush(*wxWHITE_BRUSH);
		dc.SetPen(*wxTRANSPARENT_PEN);
		dc.DrawRectangle(0, 0, pw, ph);
		return;
	}

	dc.SetBrush(wxBrush(wxColour(25, 25, 25)));
	dc.SetPen(*wxTRANSPARENT_PEN);
	dc.DrawRectangle(0, 0, pw, ph);

	if (m_hasFrame && m_frameBmp.IsOk()) {
		int ox = (pw - m_frameBmp.GetWidth()) / 2;
		int oy = (ph - m_frameBmp.GetHeight()) / 2;
		dc.DrawBitmap(m_frameBmp, ox, oy, false);

		if (m_hasFace) {
			dc.SetBrush(*wxTRANSPARENT_BRUSH);
			dc.SetPen(wxPen(wxColour(0, 230, 90), 2));
			dc.DrawRectangle(m_scaledFaceBox.x, m_scaledFaceBox.y,
				m_scaledFaceBox.width, m_scaledFaceBox.height);
		}
	}
	else {
		dc.SetTextForeground(wxColour(200, 200, 200));
		wxString msg = _("Waiting for camera...");
		wxCoord tw = 0, th = 0;
		dc.GetTextExtent(msg, &tw, &th);
		dc.DrawText(msg, (pw - tw) / 2, (ph - th) / 2);
	}

	if (m_countdown > 0) {
		wxString num = wxString::Format(_T("%d"), m_countdown);
		wxFont f = GetFont();
		f.SetPointSize(38);
		f.SetWeight(wxFONTWEIGHT_BOLD);
		dc.SetFont(f);

		const int r = 42;
		const int cx = pw / 2;
		const int cy = ph / 2;
		dc.SetBrush(wxBrush(wxColour(0, 0, 0)));
		dc.SetPen(wxPen(wxColour(255, 255, 255), 3));
		dc.DrawCircle(cx, cy, r);

		dc.SetTextForeground(*wxWHITE);
		wxCoord tw = 0, th = 0;
		dc.GetTextExtent(num, &tw, &th);
		dc.DrawText(num, cx - tw / 2, cy - th / 2);
	}

	if (!m_overlayHint.IsEmpty()) {
		wxFont f = GetFont();
		f.SetPointSize(9);
		dc.SetFont(f);
		const int barH = 22;
		dc.SetBrush(wxBrush(wxColour(0, 0, 0)));
		dc.SetPen(*wxTRANSPARENT_PEN);
		dc.DrawRectangle(0, ph - barH, pw, barH);
		dc.SetTextForeground(*wxWHITE);
		wxCoord tw = 0, th = 0;
		dc.GetTextExtent(m_overlayHint, &tw, &th);
		dc.DrawText(m_overlayHint, (pw - tw) / 2, ph - barH + (barH - th) / 2);
	}
}
