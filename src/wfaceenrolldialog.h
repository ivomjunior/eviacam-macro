/////////////////////////////////////////////////////////////////////////////
// Name:        wfaceenrolldialog.h
// Purpose:     Guided face enrollment dialog for SFace identity lock
// Copyright:   (C) 2026 eViacam fork contributors
//
//  This program is free software: you can redistribute it and/or modify
//  it under the terms of the GNU General Public License as published by
//  the Free Software Foundation, either version 3 of the License, or
//  (at your option) any later version.
/////////////////////////////////////////////////////////////////////////////
#ifndef WFACEENROLLDIALOG_H
#define WFACEENROLLDIALOG_H

#include <wx/dialog.h>
#include <wx/timer.h>

class wxStaticText;
class wxGauge;
class wxButton;

class WFaceEnrollDialog : public wxDialog
{
public:
	explicit WFaceEnrollDialog(wxWindow* parent);
	virtual ~WFaceEnrollDialog();

private:
	void OnTimer(wxTimerEvent& event);
	void OnCancelClick(wxCommandEvent& event);
	void OnCloseWindow(wxCloseEvent& event);
	void RestoreControllerState();
	void UpdateInstruction(int captured, bool faceVisible);

	wxStaticText* m_instructionText;
	wxStaticText* m_statusText;
	wxGauge* m_gauge;
	wxButton* m_btnCancel;
	wxTimer m_timer;

	int m_targetSamples;
	bool m_wasControllerEnabled;
	bool m_restored;
};

#endif // WFACEENROLLDIALOG_H
