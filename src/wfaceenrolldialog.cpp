/////////////////////////////////////////////////////////////////////////////
// Name:        wfaceenrolldialog.cpp
// Purpose:     Guided face enrollment dialog for SFace identity lock
// Copyright:   (C) 2026 eViacam fork contributors
//
//  This program is free software: you can redistribute it and/or modify
//  it under the terms of the GNU General Public License as published by
//  the Free Software Foundation, either version 3 of the License, or
//  (at your option) any later version.
/////////////////////////////////////////////////////////////////////////////
#include "wfaceenrolldialog.h"
#include "eviacamapp.h"
#include "viacamcontroller.h"
#include "visionpipeline.h"

#include <wx/sizer.h>
#include <wx/stattext.h>
#include <wx/gauge.h>
#include <wx/button.h>

enum {
	ID_ENROLL_TIMER = 16000,
	ID_ENROLL_CANCEL
};

WFaceEnrollDialog::WFaceEnrollDialog(wxWindow* parent)
	: wxDialog(parent, wxID_ANY, _("Train My Face"), wxDefaultPosition, wxDefaultSize,
		wxCAPTION | wxSYSTEM_MENU | wxCLOSE_BOX)
	, m_instructionText(NULL)
	, m_statusText(NULL)
	, m_gauge(NULL)
	, m_btnCancel(NULL)
	, m_timer(this, ID_ENROLL_TIMER)
	, m_targetSamples(20)
	, m_wasControllerEnabled(false)
	, m_restored(false)
{
	wxBoxSizer* mainSizer = new wxBoxSizer(wxVERTICAL);

	wxStaticText* titleText = new wxStaticText(this, wxID_ANY,
		_("Follow the instructions below to register your face.\nKeep only your face visible in front of the camera."));
	mainSizer->Add(titleText, 0, wxALL | wxEXPAND, 12);

	m_instructionText = new wxStaticText(this, wxID_ANY, _("Look straight ahead (normal position)"),
		wxDefaultPosition, wxSize(380, -1), wxALIGN_CENTER_HORIZONTAL | wxST_NO_AUTORESIZE);
	wxFont boldFont = m_instructionText->GetFont();
	boldFont.SetPointSize(boldFont.GetPointSize() + 2);
	boldFont.SetWeight(wxFONTWEIGHT_BOLD);
	m_instructionText->SetFont(boldFont);
	mainSizer->Add(m_instructionText, 0, wxLEFT | wxRIGHT | wxTOP | wxEXPAND, 12);

	m_gauge = new wxGauge(this, wxID_ANY, m_targetSamples, wxDefaultPosition, wxSize(380, 22), wxGA_HORIZONTAL | wxGA_SMOOTH);
	mainSizer->Add(m_gauge, 0, wxALL | wxEXPAND, 12);

	m_statusText = new wxStaticText(this, wxID_ANY, _("Position your face in front of the camera..."),
		wxDefaultPosition, wxSize(380, -1), wxALIGN_CENTER_HORIZONTAL | wxST_NO_AUTORESIZE);
	mainSizer->Add(m_statusText, 0, wxLEFT | wxRIGHT | wxBOTTOM | wxEXPAND, 12);

	m_btnCancel = new wxButton(this, ID_ENROLL_CANCEL, _("&Cancel"));
	mainSizer->Add(m_btnCancel, 0, wxALIGN_RIGHT | wxRIGHT | wxBOTTOM, 12);

	SetSizerAndFit(mainSizer);
	CentreOnParent();

	Bind(wxEVT_TIMER, &WFaceEnrollDialog::OnTimer, this, ID_ENROLL_TIMER);
	Bind(wxEVT_BUTTON, &WFaceEnrollDialog::OnCancelClick, this, ID_ENROLL_CANCEL);
	Bind(wxEVT_CLOSE_WINDOW, &WFaceEnrollDialog::OnCloseWindow, this);

	CViacamController& ctrl = wxGetApp().GetController();
	m_wasControllerEnabled = ctrl.GetEnabled();
	if (m_wasControllerEnabled) {
		ctrl.SetEnabled(false, true);
	}

	ctrl.GetVisionPipeline().StartFaceEnrollment(m_targetSamples);
	m_timer.Start(150);
}

WFaceEnrollDialog::~WFaceEnrollDialog()
{
	m_timer.Stop();
	RestoreControllerState();
}

void WFaceEnrollDialog::RestoreControllerState()
{
	if (!m_restored) {
		m_restored = true;
		CViacamController& ctrl = wxGetApp().GetController();
		if (m_wasControllerEnabled) {
			ctrl.SetEnabled(true, true);
		}
	}
}

void WFaceEnrollDialog::UpdateInstruction(int captured, bool faceVisible)
{
	if (captured < 4) {
		m_instructionText->SetLabel(_("Look straight ahead (normal position)"));
	}
	else if (captured < 8) {
		m_instructionText->SetLabel(_("Turn your head slightly to the LEFT"));
	}
	else if (captured < 12) {
		m_instructionText->SetLabel(_("Turn your head slightly to the RIGHT"));
	}
	else if (captured < 16) {
		m_instructionText->SetLabel(_("Tilt your head slightly UP"));
	}
	else {
		m_instructionText->SetLabel(_("Tilt your head slightly DOWN"));
	}

	if (faceVisible) {
		m_statusText->SetLabel(wxString::Format(_("Capturing sample %d of %d..."), captured, m_targetSamples));
	}
	else {
		m_statusText->SetLabel(_("Position your face in front of the camera..."));
	}
}

void WFaceEnrollDialog::OnTimer(wxTimerEvent& WXUNUSED(event))
{
	bool active = false;
	bool completed = false;
	bool faceVisible = false;
	int captured = 0;
	int target = m_targetSamples;

	wxGetApp().GetController().GetVisionPipeline().GetFaceEnrollmentProgress(
		active, captured, target, completed, faceVisible);

	if (target > 0) m_targetSamples = target;
	if (m_gauge) {
		int val = captured;
		if (val < 0) val = 0;
		if (val > m_targetSamples) val = m_targetSamples;
		m_gauge->SetValue(val);
	}

	if (completed) {
		m_timer.Stop();
		RestoreControllerState();
		EndModal(wxID_OK);
		return;
	}

	if (!active) {
		m_timer.Stop();
		RestoreControllerState();
		EndModal(wxID_CANCEL);
		return;
	}

	UpdateInstruction(captured, faceVisible);
}

void WFaceEnrollDialog::OnCancelClick(wxCommandEvent& WXUNUSED(event))
{
	m_timer.Stop();
	wxGetApp().GetController().GetVisionPipeline().CancelFaceEnrollment();
	RestoreControllerState();
	EndModal(wxID_CANCEL);
}

void WFaceEnrollDialog::OnCloseWindow(wxCloseEvent& WXUNUSED(event))
{
	m_timer.Stop();
	wxGetApp().GetController().GetVisionPipeline().CancelFaceEnrollment();
	RestoreControllerState();
	EndModal(wxID_CANCEL);
}
