/////////////////////////////////////////////////////////////////////////////
// Name:        wexprtraindialog.cpp
// Purpose:     Train expressions with live preview, flash & saved manager
// Copyright:   (C) 2026 eViacam fork contributors
//
//  This program is free software: you can redistribute it and/or modify
//  it under the terms of the GNU General Public License as published by
//  the Free Software Foundation, either version 3 of the License, or
//  (at your option) any later version.
/////////////////////////////////////////////////////////////////////////////
#include "wexprtraindialog.h"
#include "sampleutils.h"
#include "wsamplereviewdialog.h"
#include "eviacamapp.h"
#include "viacamcontroller.h"
#include "visionpipeline.h"
#include "expressionmanager.h"
#include "timeutil.h"

#include <wx/button.h>
#include <wx/checkbox.h>
#include <wx/gauge.h>
#include <wx/scrolwin.h>
#include <wx/sizer.h>
#include <wx/statbmp.h>
#include <wx/statbox.h>
#include <wx/statline.h>
#include <wx/stattext.h>
#include <wx/textctrl.h>

enum {
	ID_EXPRTRAIN_TIMER = 16200,
	ID_EXPRTRAIN_START,
	ID_EXPRTRAIN_VIEW_LAST,
	ID_EXPRTRAIN_RESTORE_DEFAULTS,
	ID_EXPRTRAIN_CLOSE
};

WExprTrainDialog::WExprTrainDialog(wxWindow* parent)
	: wxDialog(parent, wxID_ANY, _("Train Expression"), wxDefaultPosition, wxDefaultSize,
		wxCAPTION | wxSYSTEM_MENU | wxCLOSE_BOX)
	, m_txtName(NULL)
	, m_btnStart(NULL)
	, m_preview(NULL)
	, m_instructionText(NULL)
	, m_gauge(NULL)
	, m_statusText(NULL)
	, m_thumbScroll(NULL)
	, m_thumbSizer(NULL)
	, m_btnViewLastSamples(NULL)
	, m_savedScroll(NULL)
	, m_savedSizer(NULL)
	, m_btnRestoreDefaults(NULL)
	, m_btnClose(NULL)
	, m_timer(this, ID_EXPRTRAIN_TIMER)
	, m_phase(PHASE_IDLE)
	, m_inCountdown(false)
	, m_countdownStartMs(0)
	, m_lastCaptureMs(0)
	, m_flashBgUntilMs(0)
	, m_bgFlashing(false)
	, m_neutralTarget(4)
	, m_exprTarget(6)
	, m_wasControllerEnabled(false)
	, m_stateActive(false)
{
	m_origBg = GetBackgroundColour();

	wxBoxSizer* mainSizer = new wxBoxSizer(wxVERTICAL);

	// Top row: Name + Start training
	wxBoxSizer* nameRow = new wxBoxSizer(wxHORIZONTAL);
	nameRow->Add(new wxStaticText(this, wxID_ANY, _("Expression name:")), 0, wxALIGN_CENTER_VERTICAL | wxRIGHT, 6);
	m_txtName = new wxTextCtrl(this, wxID_ANY, wxEmptyString, wxDefaultPosition, wxSize(220, -1));
	nameRow->Add(m_txtName, 1, wxALIGN_CENTER_VERTICAL | wxRIGHT, 8);
	m_btnStart = new wxButton(this, ID_EXPRTRAIN_START, _("Start training"));
	nameRow->Add(m_btnStart, 0, wxALIGN_CENTER_VERTICAL);
	mainSizer->Add(nameRow, 0, wxALL | wxEXPAND, 10);

	// Middle split: Left = Live camera + progress; Right = Live captured thumbnails
	wxBoxSizer* midRow = new wxBoxSizer(wxHORIZONTAL);

	wxBoxSizer* leftCol = new wxBoxSizer(wxVERTICAL);
	m_preview = new CameraPreviewPanel(this, wxID_ANY, wxSize(288, 216));
	leftCol->Add(m_preview, 0, wxALIGN_CENTER_HORIZONTAL | wxBOTTOM, 6);

	m_instructionText = new wxStaticText(this, wxID_ANY,
		_("Type a name and click 'Start training' when ready."),
		wxDefaultPosition, wxSize(310, 34), wxALIGN_CENTER_HORIZONTAL | wxST_NO_AUTORESIZE);
	wxFont boldFont = m_instructionText->GetFont();
	boldFont.SetWeight(wxFONTWEIGHT_BOLD);
	m_instructionText->SetFont(boldFont);
	leftCol->Add(m_instructionText, 0, wxEXPAND | wxBOTTOM, 4);

	m_gauge = new wxGauge(this, wxID_ANY, m_neutralTarget + m_exprTarget,
		wxDefaultPosition, wxSize(310, 18), wxGA_HORIZONTAL | wxGA_SMOOTH);
	leftCol->Add(m_gauge, 0, wxEXPAND | wxBOTTOM, 4);

	m_statusText = new wxStaticText(this, wxID_ANY, wxEmptyString,
		wxDefaultPosition, wxSize(310, 20), wxALIGN_CENTER_HORIZONTAL | wxST_NO_AUTORESIZE);
	leftCol->Add(m_statusText, 0, wxEXPAND);
	midRow->Add(leftCol, 0, wxRIGHT | wxALIGN_TOP, 10);

	wxStaticBox* capBox = new wxStaticBox(this, wxID_ANY, _("Captured samples"));
	wxStaticBoxSizer* capSizer = new wxStaticBoxSizer(capBox, wxVERTICAL);
	m_thumbScroll = new wxScrolledWindow(capSizer->GetStaticBox(), wxID_ANY,
		wxDefaultPosition, wxSize(270, 224), wxVSCROLL);
	m_thumbScroll->SetScrollRate(0, 8);
	m_thumbSizer = new wxFlexGridSizer(0, 3, 6, 6);
	m_thumbScroll->SetSizer(m_thumbSizer);
	capSizer->Add(m_thumbScroll, 1, wxALL | wxEXPAND, 4);

	m_btnViewLastSamples = new wxButton(capSizer->GetStaticBox(), ID_EXPRTRAIN_VIEW_LAST, _("View samples..."));
	m_btnViewLastSamples->Enable(false);
	capSizer->Add(m_btnViewLastSamples, 0, wxALIGN_RIGHT | wxLEFT | wxRIGHT | wxBOTTOM, 4);
	midRow->Add(capSizer, 1, wxEXPAND);

	mainSizer->Add(midRow, 0, wxLEFT | wxRIGHT | wxBOTTOM | wxEXPAND, 10);

	// Bottom section: Unified "Saved expressions" manager (ALL built-ins + custom)
	wxStaticBox* savedBox = new wxStaticBox(this, wxID_ANY, _("Saved expressions"));
	wxStaticBoxSizer* savedSizer = new wxStaticBoxSizer(savedBox, wxVERTICAL);

	m_savedScroll = new wxScrolledWindow(savedSizer->GetStaticBox(), wxID_ANY,
		wxDefaultPosition, wxSize(-1, 155), wxVSCROLL);
	m_savedScroll->SetScrollRate(0, 8);
	m_savedSizer = new wxBoxSizer(wxVERTICAL);
	m_savedScroll->SetSizer(m_savedSizer);
	savedSizer->Add(m_savedScroll, 1, wxALL | wxEXPAND, 4);

	mainSizer->Add(savedSizer, 1, wxLEFT | wxRIGHT | wxBOTTOM | wxEXPAND, 10);

	// Footer row
	wxBoxSizer* footerRow = new wxBoxSizer(wxHORIZONTAL);
	m_btnRestoreDefaults = new wxButton(this, ID_EXPRTRAIN_RESTORE_DEFAULTS, _("Restore defaults"));
	footerRow->Add(m_btnRestoreDefaults, 0, wxRIGHT, 8);
	footerRow->AddStretchSpacer(1);
	m_btnClose = new wxButton(this, ID_EXPRTRAIN_CLOSE, _("Close"));
	footerRow->Add(m_btnClose, 0);
	mainSizer->Add(footerRow, 0, wxLEFT | wxRIGHT | wxBOTTOM | wxEXPAND, 10);

	SetSizerAndFit(mainSizer);
	CentreOnParent();

	Bind(wxEVT_TIMER, &WExprTrainDialog::OnTimer, this, ID_EXPRTRAIN_TIMER);
	Bind(wxEVT_BUTTON, &WExprTrainDialog::OnStartClick, this, ID_EXPRTRAIN_START);
	Bind(wxEVT_BUTTON, &WExprTrainDialog::OnViewLastSamplesClick, this, ID_EXPRTRAIN_VIEW_LAST);
	Bind(wxEVT_BUTTON, &WExprTrainDialog::OnRestoreDefaultsClick, this, ID_EXPRTRAIN_RESTORE_DEFAULTS);
	Bind(wxEVT_BUTTON, &WExprTrainDialog::OnCloseClick, this, ID_EXPRTRAIN_CLOSE);
	Bind(wxEVT_CLOSE_WINDOW, &WExprTrainDialog::OnCloseWindow, this);

	RebuildSavedExpressionsUI();
	m_timer.Start(50);
}

WExprTrainDialog::~WExprTrainDialog()
{
	m_timer.Stop();
	RestoreState();
}

void WExprTrainDialog::RestoreState()
{
	if (!m_stateActive) return;
	m_stateActive = false;
	CViacamController& ctrl = wxGetApp().GetController();
	ctrl.GetVisionPipeline().SetCaptureModeActive(false);
	if (m_wasControllerEnabled) {
		ctrl.SetEnabled(true, true);
	}
}

void WExprTrainDialog::SetTrainingControlsBusy(bool busy)
{
	if (m_txtName) m_txtName->Enable(!busy);
	if (m_btnStart) m_btnStart->SetLabel(busy ? _("&Cancel") : _("Start training"));
	if (m_btnViewLastSamples) m_btnViewLastSamples->Enable(!busy && !m_lastSavedName.IsEmpty());
	if (m_savedScroll) m_savedScroll->Enable(!busy);
	if (m_btnRestoreDefaults) {
		bool hasDel = wxGetApp().GetController().GetVisionPipeline().GetExpressionManager().HasDeletedBuiltins();
		m_btnRestoreDefaults->Enable(!busy && hasDel);
	}
	if (m_btnClose) m_btnClose->Enable(!busy);
}

void WExprTrainDialog::ClearCapturedGrid()
{
	if (!m_thumbScroll || !m_thumbSizer) return;
	m_thumbScroll->Freeze();
	m_thumbScroll->DestroyChildren();
	m_thumbSizer->Clear(false);
	m_thumbScroll->FitInside();
	m_thumbScroll->Layout();
	m_thumbScroll->Thaw();
}

void WExprTrainDialog::AppendCapturedThumb(const cv::Mat& thumbBgr, const wxString& caption)
{
	if (!m_thumbScroll || !m_thumbSizer) return;
	wxBoxSizer* cell = new wxBoxSizer(wxVERTICAL);
	wxImage img = sampleutils::BgrMatToWxImage(thumbBgr);
	wxBitmap bmp;
	if (img.IsOk()) {
		img.Rescale(64, 64, wxIMAGE_QUALITY_HIGH);
		bmp = wxBitmap(img);
	}
	else {
		bmp = wxBitmap(64, 64);
	}
	cell->Add(new wxStaticBitmap(m_thumbScroll, wxID_ANY, bmp), 0, wxALIGN_CENTER_HORIZONTAL);
	wxStaticText* lbl = new wxStaticText(m_thumbScroll, wxID_ANY, caption);
	wxFont f = lbl->GetFont();
	f.SetPointSize(7);
	lbl->SetFont(f);
	cell->Add(lbl, 0, wxALIGN_CENTER_HORIZONTAL | wxTOP, 1);

	m_thumbSizer->Add(cell, 0, wxALL, 3);
	m_thumbScroll->FitInside();
	m_thumbScroll->Layout();
	int vw = 0, vh = 0;
	m_thumbScroll->GetVirtualSize(&vw, &vh);
	m_thumbScroll->Scroll(0, vh / 8);
}

void WExprTrainDialog::RebuildSavedExpressionsUI()
{
	if (!m_savedScroll || !m_savedSizer) return;

	CExpressionManager& em = wxGetApp().GetController().GetVisionPipeline().GetExpressionManager();

	m_savedScroll->Freeze();
	m_savedScroll->DestroyChildren();
	m_savedSizer->Clear(false);

	// 1. All non-deleted built-in expressions
	for (int e = 0; e < (int)EXPR_BUILTIN_COUNT; ++e) {
		EExpressionType exprType = (EExpressionType)e;
		if (em.IsBuiltinDeleted(exprType)) continue;

		wxBoxSizer* row = new wxBoxSizer(wxHORIZONTAL);
		wxCheckBox* chk = new wxCheckBox(m_savedScroll, wxID_ANY,
			CExpressionManager::GetExpressionName(exprType));
		chk->SetValue(em.IsBuiltinEnabled(exprType));
		chk->Bind(wxEVT_CHECKBOX, [exprType, chk](wxCommandEvent&) {
			wxGetApp().GetController().GetVisionPipeline().GetExpressionManager().SetBuiltinEnabled(exprType, chk->GetValue());
		});
		row->Add(chk, 0, wxALIGN_CENTER_VERTICAL | wxRIGHT, 8);
		row->AddStretchSpacer(1);

		wxButton* delBtn = new wxButton(m_savedScroll, wxID_ANY, _("Delete"), wxDefaultPosition, wxDefaultSize, wxBU_EXACTFIT);
		delBtn->Bind(wxEVT_BUTTON, [this, exprType](wxCommandEvent&) {
			wxGetApp().GetController().GetVisionPipeline().GetExpressionManager().DeleteBuiltinExpression(exprType);
			CallAfter(&WExprTrainDialog::RebuildSavedExpressionsUI);
		});
		row->Add(delBtn, 0, wxALIGN_CENTER_VERTICAL | wxRIGHT, 4);

		m_savedSizer->Add(row, 0, wxEXPAND | wxLEFT | wxRIGHT | wxTOP, 3);
	}

	// 2. All user-trained expressions
	std::vector<wxString> customNames = em.GetCustomExpressionNames();
	if (!customNames.empty()) {
		m_savedSizer->Add(new wxStaticLine(m_savedScroll, wxID_ANY), 0, wxEXPAND | wxTOP | wxBOTTOM, 4);
	}
	for (size_t i = 0; i < customNames.size(); ++i) {
		wxString name = customNames[i];
		wxBoxSizer* row = new wxBoxSizer(wxHORIZONTAL);
		wxCheckBox* chk = new wxCheckBox(m_savedScroll, wxID_ANY, name);
		chk->SetValue(em.IsCustomEnabled(name));
		chk->Bind(wxEVT_CHECKBOX, [name, chk](wxCommandEvent&) {
			wxGetApp().GetController().GetVisionPipeline().GetExpressionManager().SetCustomEnabled(name, chk->GetValue());
		});
		row->Add(chk, 0, wxALIGN_CENTER_VERTICAL | wxRIGHT, 8);
		row->AddStretchSpacer(1);

		wxButton* viewBtn = new wxButton(m_savedScroll, wxID_ANY, _("View samples"), wxDefaultPosition, wxDefaultSize, wxBU_EXACTFIT);
		viewBtn->Bind(wxEVT_BUTTON, [this, name](wxCommandEvent&) {
			WSampleReviewDialog dlg(this, WSampleReviewDialog::MODE_EXPRESSION, name);
			dlg.ShowModal();
		});
		row->Add(viewBtn, 0, wxALIGN_CENTER_VERTICAL | wxRIGHT, 6);

		wxButton* delBtn = new wxButton(m_savedScroll, wxID_ANY, _("Delete"), wxDefaultPosition, wxDefaultSize, wxBU_EXACTFIT);
		delBtn->Bind(wxEVT_BUTTON, [this, name](wxCommandEvent&) {
			wxGetApp().GetController().GetVisionPipeline().GetExpressionManager().DeleteCustomExpression(name);
			if (m_lastSavedName.CmpNoCase(name) == 0) {
				m_lastSavedName.Clear();
				if (m_btnViewLastSamples) m_btnViewLastSamples->Enable(false);
			}
			CallAfter(&WExprTrainDialog::RebuildSavedExpressionsUI);
		});
		row->Add(delBtn, 0, wxALIGN_CENTER_VERTICAL | wxRIGHT, 4);

		m_savedSizer->Add(row, 0, wxEXPAND | wxLEFT | wxRIGHT | wxTOP, 3);
	}

	if (m_btnRestoreDefaults) {
		m_btnRestoreDefaults->Enable(em.HasDeletedBuiltins() && m_phase == PHASE_IDLE);
	}

	m_savedScroll->FitInside();
	m_savedScroll->Layout();
	m_savedScroll->Thaw();
}

void WExprTrainDialog::OnStartClick(wxCommandEvent& WXUNUSED(event))
{
	if (m_phase != PHASE_IDLE) {
		// Cancel active capture
		m_phase = PHASE_IDLE;
		m_inCountdown = false;
		m_preview->SetCountdown(0);
		RestoreState();
		SetTrainingControlsBusy(false);
		m_instructionText->SetLabel(_("Type a name and click 'Start training' when ready."));
		m_statusText->SetLabel(wxEmptyString);
		return;
	}

	wxString name = m_txtName ? m_txtName->GetValue() : wxString();
	name.Trim(true).Trim(false);
	if (name.IsEmpty()) {
		m_statusText->SetLabel(_("Please enter a name for the expression first."));
		return;
	}

	CViacamController& ctrl = wxGetApp().GetController();
	CVisionPipeline& vp = ctrl.GetVisionPipeline();
	if (!vp.IsYuNetActive()) {
		m_statusText->SetLabel(_("Face detector model (YuNet) not loaded."));
		return;
	}

	m_neutralFeats.clear();
	m_neutralThumbs.clear();
	m_exprFeats.clear();
	m_exprThumbs.clear();
	ClearCapturedGrid();
	m_gauge->SetValue(0);

	m_wasControllerEnabled = ctrl.GetEnabled();
	if (m_wasControllerEnabled) {
		ctrl.SetEnabled(false, true);
	}
	vp.SetCaptureModeActive(true);
	m_stateActive = true;

	m_activeTrainName = name;
	m_phase = PHASE_NEUTRAL;
	m_inCountdown = true;
	m_countdownStartMs = CTimeUtil::GetMiliCount();
	m_lastCaptureMs = 0;

	SetTrainingControlsBusy(true);
	m_instructionText->SetLabel(_("Step 1/2: Keep your face NEUTRAL and still..."));
	m_statusText->SetLabel(wxString::Format(_("Get ready... %d"), 3));
	m_preview->SetCountdown(3);
}

void WExprTrainDialog::OnTimer(wxTimerEvent& WXUNUSED(event))
{
	const unsigned long nowMs = CTimeUtil::GetMiliCount();
	if (m_bgFlashing && nowMs >= m_flashBgUntilMs) {
		m_bgFlashing = false;
		SetBackgroundColour(m_origBg);
		Refresh(false);
	}

	CVisionPipeline& vp = wxGetApp().GetController().GetVisionPipeline();
	cv::Mat frame;
	if (vp.GetLatestCameraFrame(frame) && m_preview) {
		m_preview->UpdateFrame(frame);
	}

	if (m_phase == PHASE_IDLE) return;

	if (m_phase == PHASE_NEUTRAL) {
		m_instructionText->SetLabel(_("Step 1/2: Keep your face NEUTRAL and still..."));
	}
	else {
		m_instructionText->SetLabel(wxString::Format(_("Step 2/2: HOLD the expression '%s'!"), m_activeTrainName.c_str()));
	}

	if (m_inCountdown) {
		unsigned long elapsed = (nowMs >= m_countdownStartMs) ? (nowMs - m_countdownStartMs) : 0UL;
		if (elapsed < 3000UL) {
			int rem = 3 - (int)(elapsed / 1000UL);
			if (rem < 1) rem = 1;
			m_preview->SetCountdown(rem);
			m_statusText->SetLabel(wxString::Format(_("Get ready... %d"), rem));
			return;
		}
		m_inCountdown = false;
		m_preview->SetCountdown(0);
		m_lastCaptureMs = 0;
	}

	// Capture 1 photo per second
	if (m_lastCaptureMs != 0 && nowMs >= m_lastCaptureMs && (nowMs - m_lastCaptureMs) < 1000UL) {
		return;
	}

	cv::Mat feat;
	cv::Mat thumbBgr;
	cv::Rect faceBox;
	if (!vp.CaptureExpressionSampleNow(feat, thumbBgr, faceBox)) {
		m_statusText->SetLabel(_("Face not detected - look at camera"));
		m_lastCaptureMs = nowMs - 650UL;
		return;
	}

	m_preview->UpdateFrame(frame, faceBox, true);
	m_preview->TriggerFlash(220);
	SetBackgroundColour(*wxWHITE);
	Refresh(false);
	m_bgFlashing = true;
	m_flashBgUntilMs = nowMs + 160UL;
	m_lastCaptureMs = nowMs;

	if (m_phase == PHASE_NEUTRAL) {
		m_neutralFeats.push_back(feat);
		m_neutralThumbs.push_back(thumbBgr);
		int n = (int)m_neutralFeats.size();
		AppendCapturedThumb(thumbBgr, wxString::Format(_("Neutral #%d"), n));
		m_gauge->SetValue(n);
		m_statusText->SetLabel(wxString::Format(_("Photo %d of %d..."), n, m_neutralTarget + m_exprTarget));

		if (n >= m_neutralTarget) {
			m_phase = PHASE_EXPRESSION;
			m_inCountdown = true;
			m_countdownStartMs = nowMs;
			m_preview->SetCountdown(3);
			m_instructionText->SetLabel(wxString::Format(_("Step 2/2: HOLD the expression '%s'!"), m_activeTrainName.c_str()));
			m_statusText->SetLabel(wxString::Format(_("Get ready... %d"), 3));
		}
	}
	else if (m_phase == PHASE_EXPRESSION) {
		m_exprFeats.push_back(feat);
		m_exprThumbs.push_back(thumbBgr);
		int e = (int)m_exprFeats.size();
		int totalDone = m_neutralTarget + e;
		AppendCapturedThumb(thumbBgr, wxString::Format(_("Expression #%d"), e));
		m_gauge->SetValue(totalDone);
		m_statusText->SetLabel(wxString::Format(_("Photo %d of %d..."), totalDone, m_neutralTarget + m_exprTarget));

		if (e >= m_exprTarget) {
			CExpressionManager& em = vp.GetExpressionManager();
			bool saved = em.CommitCustomExpressionSamples(
				m_activeTrainName, m_neutralFeats, m_neutralThumbs, m_exprFeats, m_exprThumbs);

			m_phase = PHASE_IDLE;
			m_inCountdown = false;
			RestoreState();

			if (saved) {
				m_lastSavedName = m_activeTrainName;
				if (m_txtName) m_txtName->Clear();
				m_instructionText->SetLabel(_("Expression saved!"));
				m_statusText->SetLabel(wxString::Format(_("'%s' is now available in the Expressions list."), m_lastSavedName.c_str()));
			}
			else {
				m_instructionText->SetLabel(_("Training failed"));
				m_statusText->SetLabel(_("Not enough change from neutral face. Try a more distinct expression."));
			}
			SetTrainingControlsBusy(false);
			RebuildSavedExpressionsUI();
		}
	}
}

void WExprTrainDialog::OnViewLastSamplesClick(wxCommandEvent& WXUNUSED(event))
{
	if (m_lastSavedName.IsEmpty() || m_phase != PHASE_IDLE) return;
	WSampleReviewDialog dlg(this, WSampleReviewDialog::MODE_EXPRESSION, m_lastSavedName);
	dlg.ShowModal();
}

void WExprTrainDialog::OnRestoreDefaultsClick(wxCommandEvent& WXUNUSED(event))
{
	wxGetApp().GetController().GetVisionPipeline().GetExpressionManager().RestoreBuiltinExpressions();
	RebuildSavedExpressionsUI();
}

void WExprTrainDialog::OnCloseClick(wxCommandEvent& WXUNUSED(event))
{
	m_timer.Stop();
	m_phase = PHASE_IDLE;
	RestoreState();
	EndModal(wxID_OK);
}

void WExprTrainDialog::OnCloseWindow(wxCloseEvent& WXUNUSED(event))
{
	m_timer.Stop();
	m_phase = PHASE_IDLE;
	RestoreState();
	EndModal(wxID_OK);
}
