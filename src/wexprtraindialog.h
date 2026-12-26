/////////////////////////////////////////////////////////////////////////////
// Name:        wexprtraindialog.h
// Purpose:     Guided dialog to train and manage custom facial expressions
// Copyright:   (C) 2026 eViacam fork contributors
//
//  This program is free software: you can redistribute it and/or modify
//  it under the terms of the GNU General Public License as published by
//  the Free Software Foundation, either version 3 of the License, or
//  (at your option) any later version.
/////////////////////////////////////////////////////////////////////////////
#ifndef WEXPRTRAINDIALOG_H
#define WEXPRTRAINDIALOG_H

#include <wx/dialog.h>
#include <wx/timer.h>

class wxTextCtrl;
class wxStaticText;
class wxGauge;
class wxButton;
class wxListBox;

class WExprTrainDialog : public wxDialog
{
public:
	WExprTrainDialog(wxWindow* parent);
	virtual ~WExprTrainDialog();

private:
	void OnStartClick(wxCommandEvent& event);
	void OnDeleteClick(wxCommandEvent& event);
	void OnCloseClick(wxCommandEvent& event);
	void OnCloseWindow(wxCloseEvent& event);
	void OnTimer(wxTimerEvent& event);

	void RefreshSavedList();
	void RestoreControllerState();
	void SetTrainingControlsBusy(bool busy);

	wxTextCtrl* m_txtName;
	wxButton* m_btnStart;
	wxStaticText* m_instructionText;
	wxGauge* m_gauge;
	wxStaticText* m_statusText;
	wxListBox* m_listSaved;
	wxButton* m_btnDelete;
	wxButton* m_btnClose;
	wxTimer m_timer;

	bool m_wasControllerEnabled;
	bool m_pausedForTraining;
};

#endif // WEXPRTRAINDIALOG_H
