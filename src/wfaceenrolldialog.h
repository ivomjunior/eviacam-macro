/////////////////////////////////////////////////////////////////////////////
// Name:        wfaceenrolldialog.h
// Purpose:     Guided face enrollment dialog with live preview & flash capture
// Copyright:   (C) 2026 eViacam fork contributors
//
//  This program is free software: you can redistribute it and/or modify
//  it under the terms of the GNU General Public License as published by
//  the Free Software Foundation, either version 3 of the License, or
//  (at your option) any later version.
/////////////////////////////////////////////////////////////////////////////
#ifndef WFACEENROLLDIALOG_H
#define WFACEENROLLDIALOG_H

#include <opencv2/core/mat.hpp>
#include <wx/dialog.h>
#include <wx/timer.h>
#include <vector>

class CameraPreviewPanel;
class wxStaticText;
class wxGauge;
class wxButton;
class wxScrolledWindow;
class wxBoxSizer;

class WFaceEnrollDialog : public wxDialog
{
public:
	explicit WFaceEnrollDialog(wxWindow* parent);
	virtual ~WFaceEnrollDialog();

private:
	void OnTimer(wxTimerEvent& event);
	void OnStartClick(wxCommandEvent& event);
	void OnViewSamplesClick(wxCommandEvent& event);
	void OnCloseClick(wxCommandEvent& event);
	void OnCloseWindow(wxCloseEvent& event);

	void RestoreState();
	void ClearStrip();
	void AppendThumbToStrip(const cv::Mat& thumbBgr, const wxString& caption);

	CameraPreviewPanel* m_preview;
	wxStaticText* m_instructionText;
	wxStaticText* m_statusText;
	wxGauge* m_gauge;
	wxScrolledWindow* m_stripScroll;
	wxBoxSizer* m_stripSizer;
	wxButton* m_btnStart;
	wxButton* m_btnViewSamples;
	wxButton* m_btnClose;
	wxTimer m_timer;

	int m_targetSamples;
	bool m_capturing;
	bool m_inCountdown;
	int m_lastPoseGroup;
	unsigned long m_countdownStartMs;
	unsigned long m_lastCaptureMs;
	unsigned long m_flashBgUntilMs;
	wxColour m_origBg;
	bool m_bgFlashing;

	std::vector<cv::Mat> m_capturedEmbeddings;
	std::vector<cv::Mat> m_capturedThumbs;

	bool m_savedThisSession;
	bool m_wasControllerEnabled;
	bool m_stateActive;
};

#endif // WFACEENROLLDIALOG_H
