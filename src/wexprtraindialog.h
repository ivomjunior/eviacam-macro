/////////////////////////////////////////////////////////////////////////////
// Name:        wexprtraindialog.h
// Purpose:     Train expressions with live preview, flash & saved manager
// Copyright:   (C) 2026 eViacam fork contributors
//
//  This program is free software: you can redistribute it and/or modify
//  it under the terms of the GNU General Public License as published by
//  the Free Software Foundation, either version 3 of the License, or
//  (at your option) any later version.
/////////////////////////////////////////////////////////////////////////////
#ifndef WEXPRTRAINDIALOG_H
#define WEXPRTRAINDIALOG_H

#include <opencv2/core/mat.hpp>
#include <wx/dialog.h>
#include <wx/timer.h>
#include <vector>

class CameraPreviewPanel;
class wxTextCtrl;
class wxStaticText;
class wxGauge;
class wxButton;
class wxScrolledWindow;
class wxFlexGridSizer;
class wxBoxSizer;

class WExprTrainDialog : public wxDialog
{
public:
	WExprTrainDialog(wxWindow* parent);
	virtual ~WExprTrainDialog();

private:
	enum ECapPhase {
		PHASE_IDLE = 0,
		PHASE_NEUTRAL,
		PHASE_EXPRESSION
	};

	void OnStartClick(wxCommandEvent& event);
	void OnViewLastSamplesClick(wxCommandEvent& event);
	void OnRestoreDefaultsClick(wxCommandEvent& event);
	void OnCloseClick(wxCommandEvent& event);
	void OnCloseWindow(wxCloseEvent& event);
	void OnTimer(wxTimerEvent& event);

	void RebuildSavedExpressionsUI();
	void ClearCapturedGrid();
	void AppendCapturedThumb(const cv::Mat& thumbBgr, const wxString& caption);
	void RestoreState();
	void SetTrainingControlsBusy(bool busy);

	wxTextCtrl* m_txtName;
	wxButton* m_btnStart;
	CameraPreviewPanel* m_preview;
	wxStaticText* m_instructionText;
	wxGauge* m_gauge;
	wxStaticText* m_statusText;

	wxScrolledWindow* m_thumbScroll;
	wxFlexGridSizer* m_thumbSizer;
	wxButton* m_btnViewLastSamples;

	wxScrolledWindow* m_savedScroll;
	wxBoxSizer* m_savedSizer;
	wxButton* m_btnRestoreDefaults;
	wxButton* m_btnClose;
	wxTimer m_timer;

	ECapPhase m_phase;
	wxString m_activeTrainName;
	wxString m_lastSavedName;
	bool m_inCountdown;
	unsigned long m_countdownStartMs;
	unsigned long m_lastCaptureMs;
	unsigned long m_flashBgUntilMs;
	wxColour m_origBg;
	bool m_bgFlashing;

	int m_neutralTarget;
	int m_exprTarget;
	std::vector<cv::Mat> m_neutralFeats;
	std::vector<cv::Mat> m_neutralThumbs;
	std::vector<cv::Mat> m_exprFeats;
	std::vector<cv::Mat> m_exprThumbs;

	bool m_wasControllerEnabled;
	bool m_stateActive;
};

#endif // WEXPRTRAINDIALOG_H
