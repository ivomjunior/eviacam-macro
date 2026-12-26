/////////////////////////////////////////////////////////////////////////////
// Name:        wsamplereviewdialog.h
// Purpose:     View saved face/expression sample photos & selectively retake
// Copyright:   (C) 2026 eViacam fork contributors
//
//  This program is free software: you can redistribute it and/or modify
//  it under the terms of the GNU General Public License as published by
//  the Free Software Foundation, either version 3 of the License, or
//  (at your option) any later version.
/////////////////////////////////////////////////////////////////////////////
#ifndef WSAMPLEREVIEWDIALOG_H
#define WSAMPLEREVIEWDIALOG_H

#include <opencv2/core/mat.hpp>
#include <wx/dialog.h>
#include <wx/timer.h>
#include <vector>

class CameraPreviewPanel;
class wxStaticText;
class wxGauge;
class wxButton;
class wxCheckBox;
class wxScrolledWindow;
class wxFlexGridSizer;
class wxBoxSizer;

struct SampleRetakeTask {
	size_t index;
	bool isNeutral;
	int groupId;
	wxString label;
	wxString instruction;

	SampleRetakeTask() : index(0), isNeutral(false), groupId(0) {}
};

class WSampleRetakeDialog : public wxDialog
{
public:
	WSampleRetakeDialog(wxWindow* parent, bool isFaceMode,
		const wxString& title, const std::vector<SampleRetakeTask>& tasks);
	virtual ~WSampleRetakeDialog();

	const std::vector<cv::Mat>& GetCapturedData() const { return m_capturedData; }
	const std::vector<cv::Mat>& GetCapturedThumbs() const { return m_capturedThumbs; }

private:
	void OnTimer(wxTimerEvent& event);
	void OnCancelClick(wxCommandEvent& event);
	void OnCloseWindow(wxCloseEvent& event);
	void RestoreState();
	void AppendThumbToStrip(const cv::Mat& thumbBgr, const wxString& caption);

	bool m_isFaceMode;
	std::vector<SampleRetakeTask> m_tasks;
	std::vector<cv::Mat> m_capturedData;
	std::vector<cv::Mat> m_capturedThumbs;

	CameraPreviewPanel* m_preview;
	wxStaticText* m_instructionText;
	wxGauge* m_gauge;
	wxStaticText* m_statusText;
	wxScrolledWindow* m_stripScroll;
	wxBoxSizer* m_stripSizer;
	wxButton* m_btnCancel;
	wxTimer m_timer;

	size_t m_curTask;
	bool m_inCountdown;
	unsigned long m_countdownStartMs;
	unsigned long m_lastCaptureMs;
	unsigned long m_flashBgUntilMs;
	wxColour m_origBg;
	bool m_bgFlashing;

	bool m_wasControllerEnabled;
	bool m_stateActive;
};

class WSampleReviewDialog : public wxDialog
{
public:
	enum EReviewMode {
		MODE_FACE = 0,
		MODE_EXPRESSION
	};

	WSampleReviewDialog(wxWindow* parent, EReviewMode mode, const wxString& exprName = wxEmptyString);
	virtual ~WSampleReviewDialog();

private:
	struct SampleItem {
		size_t index;
		bool isNeutral;
		int groupId;
		wxString label;
		wxCheckBox* chk;
	};

	void RebuildGrid();
	void UpdateRetakeButtonState();
	void OnCheckChanged(wxCommandEvent& event);
	void OnSelectAllClick(wxCommandEvent& event);
	void OnUnselectAllClick(wxCommandEvent& event);
	void OnRetakeClick(wxCommandEvent& event);
	void OnCloseClick(wxCommandEvent& event);

	EReviewMode m_mode;
	wxString m_exprName;
	std::vector<SampleItem> m_items;

	wxStaticText* m_infoText;
	wxScrolledWindow* m_gridScroll;
	wxFlexGridSizer* m_gridSizer;
	wxButton* m_btnSelectAll;
	wxButton* m_btnUnselectAll;
	wxButton* m_btnRetake;
	wxButton* m_btnClose;
	wxStaticText* m_statusText;
};

#endif // WSAMPLEREVIEWDIALOG_H
