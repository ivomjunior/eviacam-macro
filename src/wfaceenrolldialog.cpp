/////////////////////////////////////////////////////////////////////////////
// Name:        wfaceenrolldialog.cpp
// Purpose:     Guided face enrollment dialog with live preview & flash capture
// Copyright:   (C) 2026 eViacam fork contributors
//
//  This program is free software: you can redistribute it and/or modify
//  it under the terms of the GNU General Public License as published by
//  the Free Software Foundation, either version 3 of the License, or
//  (at your option) any later version.
/////////////////////////////////////////////////////////////////////////////
#include "wfaceenrolldialog.h"
#include "sampleutils.h"
#include "wsamplereviewdialog.h"
#include "eviacamapp.h"
#include "viacamcontroller.h"
#include "visionpipeline.h"
#include "timeutil.h"

#include <wx/button.h>
#include <wx/gauge.h>
#include <wx/scrolwin.h>
#include <wx/sizer.h>
#include <wx/statbmp.h>
#include <wx/stattext.h>

enum {
	ID_ENROLL_TIMER = 16000,
	ID_ENROLL_START,
	ID_ENROLL_VIEW_SAMPLES,
	ID_ENROLL_CLOSE
};

WFaceEnrollDialog::WFaceEnrollDialog(wxWindow* parent)
	: wxDialog(parent, wxID_ANY, _("Train My Face"), wxDefaultPosition, wxDefaultSize,
		wxCAPTION | wxSYSTEM_MENU | wxCLOSE_BOX)
	, m_preview(NULL)
	, m_instructionText(NULL)
	, m_statusText(NULL)
	, m_gauge(NULL)
	, m_stripScroll(NULL)
	, m_stripSizer(NULL)
	, m_btnStart(NULL)
	, m_btnViewSamples(NULL)
	, m_btnClose(NULL)
	, m_timer(this, ID_ENROLL_TIMER)
	, m_targetSamples(15) // 5 poses x 3 photos
	, m_capturing(false)
	, m_inCountdown(false)
	, m_lastPoseGroup(-1)
	, m_countdownStartMs(0)
	, m_lastCaptureMs(0)
	, m_flashBgUntilMs(0)
	, m_bgFlashing(false)
	, m_savedThisSession(false)
	, m_wasControllerEnabled(false)
	, m_stateActive(false)
{
	m_origBg = GetBackgroundColour();

	wxBoxSizer* mainSizer = new wxBoxSizer(wxVERTICAL);

	wxStaticText* introText = new wxStaticText(this, wxID_ANY,
		_("Click 'Start training' to capture 15 photos (5 poses, 1 photo per second).\nA 3-second countdown starts before each pose."));
	mainSizer->Add(introText, 0, wxALL | wxEXPAND, 10);

	m_preview = new CameraPreviewPanel(this, wxID_ANY, wxSize(320, 240));
	mainSizer->Add(m_preview, 0, wxALIGN_CENTER_HORIZONTAL | wxLEFT | wxRIGHT, 10);

	m_instructionText = new wxStaticText(this, wxID_ANY, _("Click 'Start training' when ready."),
		wxDefaultPosition, wxSize(460, -1), wxALIGN_CENTER_HORIZONTAL | wxST_NO_AUTORESIZE);
	wxFont boldFont = m_instructionText->GetFont();
	boldFont.SetPointSize(boldFont.GetPointSize() + 1);
	boldFont.SetWeight(wxFONTWEIGHT_BOLD);
	m_instructionText->SetFont(boldFont);
	mainSizer->Add(m_instructionText, 0, wxLEFT | wxRIGHT | wxTOP | wxEXPAND, 10);

	m_gauge = new wxGauge(this, wxID_ANY, m_targetSamples, wxDefaultPosition, wxSize(460, 20), wxGA_HORIZONTAL | wxGA_SMOOTH);
	mainSizer->Add(m_gauge, 0, wxALL | wxEXPAND, 10);

	m_statusText = new wxStaticText(this, wxID_ANY, wxEmptyString,
		wxDefaultPosition, wxSize(460, -1), wxALIGN_CENTER_HORIZONTAL | wxST_NO_AUTORESIZE);
	mainSizer->Add(m_statusText, 0, wxLEFT | wxRIGHT | wxBOTTOM | wxEXPAND, 6);

	m_stripScroll = new wxScrolledWindow(this, wxID_ANY, wxDefaultPosition, wxSize(460, 96), wxHSCROLL);
	m_stripScroll->SetScrollRate(8, 0);
	m_stripSizer = new wxBoxSizer(wxHORIZONTAL);
	m_stripScroll->SetSizer(m_stripSizer);
	mainSizer->Add(m_stripScroll, 0, wxLEFT | wxRIGHT | wxBOTTOM | wxEXPAND, 10);

	wxBoxSizer* btnRow = new wxBoxSizer(wxHORIZONTAL);
	m_btnStart = new wxButton(this, ID_ENROLL_START, _("Start training"));
	btnRow->Add(m_btnStart, 0, wxRIGHT, 8);

	m_btnViewSamples = new wxButton(this, ID_ENROLL_VIEW_SAMPLES, _("View samples..."));
	m_btnViewSamples->Enable(wxGetApp().GetController().GetVisionPipeline().HasEnrolledFaceProfile());
	btnRow->Add(m_btnViewSamples, 0, wxRIGHT, 8);

	btnRow->AddStretchSpacer(1);
	m_btnClose = new wxButton(this, ID_ENROLL_CLOSE, _("Close"));
	btnRow->Add(m_btnClose, 0);
	mainSizer->Add(btnRow, 0, wxLEFT | wxRIGHT | wxBOTTOM | wxEXPAND, 12);

	SetSizerAndFit(mainSizer);
	CentreOnParent();

	Bind(wxEVT_TIMER, &WFaceEnrollDialog::OnTimer, this, ID_ENROLL_TIMER);
	Bind(wxEVT_BUTTON, &WFaceEnrollDialog::OnStartClick, this, ID_ENROLL_START);
	Bind(wxEVT_BUTTON, &WFaceEnrollDialog::OnViewSamplesClick, this, ID_ENROLL_VIEW_SAMPLES);
	Bind(wxEVT_BUTTON, &WFaceEnrollDialog::OnCloseClick, this, ID_ENROLL_CLOSE);
	Bind(wxEVT_CLOSE_WINDOW, &WFaceEnrollDialog::OnCloseWindow, this);

	// Keep eViacam enabled while idle so the user can click Start / View samples!
	m_timer.Start(50);
}

WFaceEnrollDialog::~WFaceEnrollDialog()
{
	m_timer.Stop();
	RestoreState();
}

void WFaceEnrollDialog::RestoreState()
{
	if (!m_stateActive) return;
	m_stateActive = false;
	CViacamController& ctrl = wxGetApp().GetController();
	ctrl.GetVisionPipeline().SetCaptureModeActive(false);
	if (m_wasControllerEnabled) {
		ctrl.SetEnabled(true, true);
	}
}

void WFaceEnrollDialog::ClearStrip()
{
	if (!m_stripScroll || !m_stripSizer) return;
	m_stripScroll->Freeze();
	m_stripScroll->DestroyChildren();
	m_stripSizer->Clear(false);
	m_stripScroll->FitInside();
	m_stripScroll->Layout();
	m_stripScroll->Thaw();
}

void WFaceEnrollDialog::AppendThumbToStrip(const cv::Mat& thumbBgr, const wxString& caption)
{
	if (!m_stripScroll || !m_stripSizer) return;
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
	cell->Add(new wxStaticBitmap(m_stripScroll, wxID_ANY, bmp), 0, wxALIGN_CENTER_HORIZONTAL);
	wxStaticText* lbl = new wxStaticText(m_stripScroll, wxID_ANY, caption);
	wxFont f = lbl->GetFont();
	f.SetPointSize(7);
	lbl->SetFont(f);
	cell->Add(lbl, 0, wxALIGN_CENTER_HORIZONTAL | wxTOP, 2);

	m_stripSizer->Add(cell, 0, wxALL, 4);
	m_stripScroll->FitInside();
	m_stripScroll->Layout();
	int vw = 0, vh = 0;
	m_stripScroll->GetVirtualSize(&vw, &vh);
	m_stripScroll->Scroll(vw / 8, 0);
}

void WFaceEnrollDialog::OnStartClick(wxCommandEvent& WXUNUSED(event))
{
	CViacamController& ctrl = wxGetApp().GetController();
	CVisionPipeline& vp = ctrl.GetVisionPipeline();
	if (!vp.IsFaceIdentityAvailable()) {
		m_statusText->SetLabel(_("AI face models not available (using Haar fallback)."));
		return;
	}

	if (m_capturing) {
		// Cancel active capture
		m_capturing = false;
		m_inCountdown = false;
		m_preview->SetCountdown(0);
		RestoreState();
		m_btnStart->SetLabel(_("Start training"));
		m_btnViewSamples->Enable(vp.HasEnrolledFaceProfile());
		m_btnClose->Enable(true);
		m_instructionText->SetLabel(_("Click 'Start training' when ready."));
		m_statusText->SetLabel(wxEmptyString);
		return;
	}

	m_capturedEmbeddings.clear();
	m_capturedThumbs.clear();
	ClearStrip();
	m_gauge->SetValue(0);

	m_wasControllerEnabled = ctrl.GetEnabled();
	if (m_wasControllerEnabled) {
		ctrl.SetEnabled(false, true);
	}
	vp.SetCaptureModeActive(true);
	m_stateActive = true;

	m_capturing = true;
	m_inCountdown = true;
	m_lastPoseGroup = 0;
	m_countdownStartMs = CTimeUtil::GetMiliCount();
	m_lastCaptureMs = 0;

	m_btnStart->SetLabel(_("&Cancel"));
	m_btnViewSamples->Enable(false);
	m_btnClose->Enable(false);
	m_instructionText->SetLabel(sampleutils::GetFacePoseInstruction(0, m_targetSamples));
	m_statusText->SetLabel(wxString::Format(_("Get ready... %d"), 3));
	m_preview->SetCountdown(3);
}

void WFaceEnrollDialog::OnTimer(wxTimerEvent& WXUNUSED(event))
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

	if (!m_capturing) return;

	int curIdx = (int)m_capturedEmbeddings.size();
	if (curIdx >= m_targetSamples) return;

	int poseGroup = sampleutils::GetFacePoseGroup(curIdx, m_targetSamples);
	m_instructionText->SetLabel(sampleutils::GetFacePoseInstruction(curIdx, m_targetSamples));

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

	cv::Mat emb;
	cv::Mat thumbBgr;
	cv::Rect faceBox;
	if (!vp.CaptureFaceSampleNow(emb, thumbBgr, faceBox)) {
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

	m_capturedEmbeddings.push_back(emb);
	m_capturedThumbs.push_back(thumbBgr);
	wxString cap = wxString::Format(_T("#%d (%s)"), curIdx + 1,
		sampleutils::GetFacePoseLabel(curIdx, m_targetSamples).c_str());
	AppendThumbToStrip(thumbBgr, cap);

	int capturedCount = (int)m_capturedEmbeddings.size();
	m_gauge->SetValue(capturedCount);
	m_lastCaptureMs = nowMs;
	m_statusText->SetLabel(wxString::Format(_("Photo %d of %d..."), capturedCount, m_targetSamples));

	if (capturedCount >= m_targetSamples) {
		vp.CommitEnrolledFaceSamples(m_capturedEmbeddings, m_capturedThumbs);
		m_capturing = false;
		m_inCountdown = false;
		m_savedThisSession = true;
		RestoreState();

		m_btnStart->SetLabel(_("Train again"));
		m_btnViewSamples->Enable(true);
		m_btnClose->Enable(true);
		m_instructionText->SetLabel(_("Face profile trained!"));
		m_statusText->SetLabel(wxString::Format(_("%d samples saved. Click 'View samples...' to review or retake."), capturedCount));
		return;
	}

	int nextGroup = sampleutils::GetFacePoseGroup(capturedCount, m_targetSamples);
	if (nextGroup != poseGroup) {
		m_inCountdown = true;
		m_lastPoseGroup = nextGroup;
		m_countdownStartMs = nowMs;
		m_preview->SetCountdown(3);
	}
}

void WFaceEnrollDialog::OnViewSamplesClick(wxCommandEvent& WXUNUSED(event))
{
	if (m_capturing) return;
	WSampleReviewDialog dlg(this, WSampleReviewDialog::MODE_FACE);
	dlg.ShowModal();
	m_btnViewSamples->Enable(wxGetApp().GetController().GetVisionPipeline().HasEnrolledFaceProfile());
}

void WFaceEnrollDialog::OnCloseClick(wxCommandEvent& WXUNUSED(event))
{
	m_timer.Stop();
	m_capturing = false;
	RestoreState();
	EndModal(m_savedThisSession ? wxID_OK : wxID_CANCEL);
}

void WFaceEnrollDialog::OnCloseWindow(wxCloseEvent& WXUNUSED(event))
{
	m_timer.Stop();
	m_capturing = false;
	RestoreState();
	EndModal(m_savedThisSession ? wxID_OK : wxID_CANCEL);
}
