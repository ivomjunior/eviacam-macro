/////////////////////////////////////////////////////////////////////////////
// Name:        wexprtraindialog.cpp
// Purpose:     Guided dialog to train and manage custom facial expressions
// Copyright:   (C) 2026 eViacam fork contributors
//
//  This program is free software: you can redistribute it and/or modify
//  it under the terms of the GNU General Public License as published by
//  the Free Software Foundation, either version 3 of the License, or
//  (at your option) any later version.
/////////////////////////////////////////////////////////////////////////////
#include "wexprtraindialog.h"
#include "eviacamapp.h"
#include "viacamcontroller.h"
#include "visionpipeline.h"
#include "expressionmanager.h"

#include <wx/sizer.h>
#include <wx/statbox.h>
#include <wx/stattext.h>
#include <wx/textctrl.h>
#include <wx/gauge.h>
#include <wx/button.h>
#include <wx/listbox.h>

enum {
	ID_EXPRTRAIN_TIMER = 16200,
	ID_EXPRTRAIN_START,
	ID_EXPRTRAIN_DELETE,
	ID_EXPRTRAIN_CLOSE
};

WExprTrainDialog::WExprTrainDialog(wxWindow* parent)
	: wxDialog(parent, wxID_ANY, _("Train Expression"), wxDefaultPosition, wxDefaultSize,
		wxCAPTION | wxSYSTEM_MENU | wxCLOSE_BOX)
	, m_txtName(NULL)
	, m_btnStart(NULL)
	, m_instructionText(NULL)
	, m_gauge(NULL)
	, m_statusText(NULL)
	, m_listSaved(NULL)
	, m_btnDelete(NULL)
	, m_btnClose(NULL)
	, m_timer(this, ID_EXPRTRAIN_TIMER)
	, m_wasControllerEnabled(false)
	, m_pausedForTraining(false)
{
	wxBoxSizer* mainSizer = new wxBoxSizer(wxVERTICAL);

	wxStaticText* introText = new wxStaticText(this, wxID_ANY,
		_("Name your expression and click Start training.\nKeep a neutral face first, then perform and hold your expression."));
	mainSizer->Add(introText, 0, wxALL | wxEXPAND, 12);

	wxBoxSizer* nameRow = new wxBoxSizer(wxHORIZONTAL);
	nameRow->Add(new wxStaticText(this, wxID_ANY, _("Expression name:")), 0, wxALIGN_CENTER_VERTICAL | wxRIGHT, 6);
	m_txtName = new wxTextCtrl(this, wxID_ANY, wxEmptyString, wxDefaultPosition, wxSize(220, -1));
	nameRow->Add(m_txtName, 1, wxALIGN_CENTER_VERTICAL | wxRIGHT, 8);
	m_btnStart = new wxButton(this, ID_EXPRTRAIN_START, _("Start training"));
	nameRow->Add(m_btnStart, 0, wxALIGN_CENTER_VERTICAL);
	mainSizer->Add(nameRow, 0, wxLEFT | wxRIGHT | wxBOTTOM | wxEXPAND, 12);

	m_instructionText = new wxStaticText(this, wxID_ANY,
		_("Type a name and click 'Start training' when ready."),
		wxDefaultPosition, wxSize(440, -1), wxALIGN_CENTER_HORIZONTAL | wxST_NO_AUTORESIZE);
	wxFont boldFont = m_instructionText->GetFont();
	boldFont.SetPointSize(boldFont.GetPointSize() + 1);
	boldFont.SetWeight(wxFONTWEIGHT_BOLD);
	m_instructionText->SetFont(boldFont);
	mainSizer->Add(m_instructionText, 0, wxLEFT | wxRIGHT | wxTOP | wxEXPAND, 12);

	m_gauge = new wxGauge(this, wxID_ANY, 100, wxDefaultPosition, wxSize(440, 22), wxGA_HORIZONTAL | wxGA_SMOOTH);
	mainSizer->Add(m_gauge, 0, wxALL | wxEXPAND, 12);

	m_statusText = new wxStaticText(this, wxID_ANY, wxEmptyString,
		wxDefaultPosition, wxSize(440, -1), wxALIGN_CENTER_HORIZONTAL | wxST_NO_AUTORESIZE);
	mainSizer->Add(m_statusText, 0, wxLEFT | wxRIGHT | wxBOTTOM | wxEXPAND, 12);

	wxStaticBox* savedBox = new wxStaticBox(this, wxID_ANY, _("Saved custom expressions"));
	wxStaticBoxSizer* savedSizer = new wxStaticBoxSizer(savedBox, wxHORIZONTAL);
	m_listSaved = new wxListBox(savedSizer->GetStaticBox(), wxID_ANY, wxDefaultPosition, wxSize(-1, 80));
	savedSizer->Add(m_listSaved, 1, wxALL | wxEXPAND, 6);
	m_btnDelete = new wxButton(savedSizer->GetStaticBox(), ID_EXPRTRAIN_DELETE, _("Delete selected"));
	savedSizer->Add(m_btnDelete, 0, wxALIGN_TOP | wxTOP | wxRIGHT, 6);
	mainSizer->Add(savedSizer, 0, wxLEFT | wxRIGHT | wxBOTTOM | wxEXPAND, 12);

	m_btnClose = new wxButton(this, ID_EXPRTRAIN_CLOSE, _("Close"));
	mainSizer->Add(m_btnClose, 0, wxALIGN_RIGHT | wxRIGHT | wxBOTTOM, 12);

	SetSizerAndFit(mainSizer);
	CentreOnParent();

	Bind(wxEVT_TIMER, &WExprTrainDialog::OnTimer, this, ID_EXPRTRAIN_TIMER);
	Bind(wxEVT_BUTTON, &WExprTrainDialog::OnStartClick, this, ID_EXPRTRAIN_START);
	Bind(wxEVT_BUTTON, &WExprTrainDialog::OnDeleteClick, this, ID_EXPRTRAIN_DELETE);
	Bind(wxEVT_BUTTON, &WExprTrainDialog::OnCloseClick, this, ID_EXPRTRAIN_CLOSE);
	Bind(wxEVT_CLOSE_WINDOW, &WExprTrainDialog::OnCloseWindow, this);

	RefreshSavedList();
}

WExprTrainDialog::~WExprTrainDialog()
{
	m_timer.Stop();
	wxGetApp().GetController().GetVisionPipeline().GetExpressionManager().CancelCustomTraining();
	RestoreControllerState();
}

void WExprTrainDialog::RefreshSavedList()
{
	if (!m_listSaved) return;
	m_listSaved->Clear();
	std::vector<wxString> names =
		wxGetApp().GetController().GetVisionPipeline().GetExpressionManager().GetCustomExpressionNames();
	for (size_t i = 0; i < names.size(); ++i) {
		m_listSaved->Append(names[i]);
	}
	if (m_btnDelete) {
		m_btnDelete->Enable(!names.empty());
	}
}

void WExprTrainDialog::SetTrainingControlsBusy(bool busy)
{
	if (m_txtName) m_txtName->Enable(!busy);
	if (m_btnStart) m_btnStart->Enable(!busy);
	if (m_btnDelete) m_btnDelete->Enable(!busy && m_listSaved && m_listSaved->GetCount() > 0);
}

void WExprTrainDialog::RestoreControllerState()
{
	if (m_pausedForTraining) {
		m_pausedForTraining = false;
		if (m_wasControllerEnabled) {
			wxGetApp().GetController().SetEnabled(true, true);
		}
	}
}

void WExprTrainDialog::OnStartClick(wxCommandEvent& WXUNUSED(event))
{
	wxString name = m_txtName ? m_txtName->GetValue() : wxString();
	name.Trim(true).Trim(false);
	if (name.IsEmpty()) {
		m_statusText->SetLabel(_("Please enter a name for the expression first."));
		return;
	}

	CViacamController& ctrl = wxGetApp().GetController();
	if (!ctrl.GetVisionPipeline().IsYuNetActive()) {
		m_statusText->SetLabel(_("Face detector model (YuNet) not loaded."));
		return;
	}

	// Pause pointer control only while actively capturing training frames
	m_wasControllerEnabled = ctrl.GetEnabled();
	if (m_wasControllerEnabled) {
		ctrl.SetEnabled(false, true);
		m_pausedForTraining = true;
	}

	CExpressionManager& em = ctrl.GetVisionPipeline().GetExpressionManager();
	if (!em.StartCustomTraining(name)) {
		RestoreControllerState();
		return;
	}

	m_gauge->SetValue(0);
	SetTrainingControlsBusy(true);
	m_instructionText->SetLabel(_("Step 1/2: Keep your face NEUTRAL and still..."));
	m_statusText->SetLabel(_("Capturing neutral baseline..."));
	m_timer.Start(150);
}

void WExprTrainDialog::OnTimer(wxTimerEvent& WXUNUSED(event))
{
	bool active = false;
	EExprTrainPhase phase = TRAIN_IDLE;
	int progressPct = 0;
	bool completed = false;
	bool failed = false;
	bool faceVisible = false;
	wxString name;

	CExpressionManager& em = wxGetApp().GetController().GetVisionPipeline().GetExpressionManager();
	em.GetCustomTrainingStatus(active, phase, progressPct, completed, failed, faceVisible, name);

	if (m_gauge) {
		m_gauge->SetValue(progressPct);
	}

	if (completed) {
		m_timer.Stop();
		RestoreControllerState();
		SetTrainingControlsBusy(false);
		RefreshSavedList();
		if (m_txtName) m_txtName->Clear();
		m_instructionText->SetLabel(_("Expression saved!"));
		m_statusText->SetLabel(wxString::Format(_("'%s' is now available in the Expressions list."), name.c_str()));
		return;
	}

	if (failed) {
		m_timer.Stop();
		RestoreControllerState();
		SetTrainingControlsBusy(false);
		m_instructionText->SetLabel(_("Training failed"));
		m_statusText->SetLabel(_("Not enough change from neutral face. Try a more distinct expression."));
		return;
	}

	if (!active) {
		m_timer.Stop();
		RestoreControllerState();
		SetTrainingControlsBusy(false);
		return;
	}

	if (phase == TRAIN_NEUTRAL) {
		m_instructionText->SetLabel(_("Step 1/2: Keep your face NEUTRAL and still..."));
		m_statusText->SetLabel(faceVisible
			? _("Capturing neutral baseline...")
			: _("Position your face in front of the camera..."));
	}
	else if (phase == TRAIN_PREPARE) {
		m_instructionText->SetLabel(wxString::Format(_("Get ready: make the expression '%s' now!"), name.c_str()));
		m_statusText->SetLabel(faceVisible
			? _("Capturing expression samples...")
			: _("Position your face in front of the camera..."));
	}
	else if (phase == TRAIN_EXPRESSION) {
		m_instructionText->SetLabel(wxString::Format(_("Step 2/2: HOLD the expression '%s'!"), name.c_str()));
		m_statusText->SetLabel(faceVisible
			? _("Capturing expression samples...")
			: _("Position your face in front of the camera..."));
	}
}

void WExprTrainDialog::OnDeleteClick(wxCommandEvent& WXUNUSED(event))
{
	if (!m_listSaved) return;
	int sel = m_listSaved->GetSelection();
	if (sel == wxNOT_FOUND) return;
	wxString name = m_listSaved->GetString((unsigned int)sel);
	wxGetApp().GetController().GetVisionPipeline().GetExpressionManager().DeleteCustomExpression(name);
	RefreshSavedList();
}

void WExprTrainDialog::OnCloseClick(wxCommandEvent& WXUNUSED(event))
{
	m_timer.Stop();
	wxGetApp().GetController().GetVisionPipeline().GetExpressionManager().CancelCustomTraining();
	RestoreControllerState();
	EndModal(wxID_OK);
}

void WExprTrainDialog::OnCloseWindow(wxCloseEvent& WXUNUSED(event))
{
	m_timer.Stop();
	wxGetApp().GetController().GetVisionPipeline().GetExpressionManager().CancelCustomTraining();
	RestoreControllerState();
	EndModal(wxID_OK);
}
