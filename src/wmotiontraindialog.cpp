/////////////////////////////////////////////////////////////////////////////
// Name:        wmotiontraindialog.cpp
// Purpose:     Guided personalized motion training dialog (Stage 3A)
// Copyright:   (C) 2026 eViacam fork contributors
//
//  This program is free software: you can redistribute it and/or modify
//  it under the terms of the GNU General Public License as published by
//  the Free Software Foundation, either version 3 of the License, or
//  (at your option) any later version.
/////////////////////////////////////////////////////////////////////////////
#include "wmotiontraindialog.h"
#include "eviacamapp.h"
#include "viacamcontroller.h"
#include "pointeraction.h"
#include "timeutil.h"

#include <wx/sizer.h>
#include <wx/stattext.h>
#include <wx/gauge.h>
#include <wx/button.h>
#include <cmath>
#include <algorithm>

enum {
	ID_MTRAIN_TIMER = 16100,
	ID_MTRAIN_CANCEL
};

static const unsigned long PHASE_DURATION_MS = 3000UL;
static const int TOTAL_PHASES = 5;

static float ClampVal(float v, float lo, float hi)
{
	if (v < lo) return lo;
	if (v > hi) return hi;
	return v;
}

WMotionTrainDialog::WMotionTrainDialog(wxWindow* parent)
	: wxDialog(parent, wxID_ANY, _("Train My Movements"), wxDefaultPosition, wxDefaultSize,
		wxCAPTION | wxSYSTEM_MENU | wxCLOSE_BOX)
	, m_instructionText(NULL)
	, m_statusText(NULL)
	, m_gauge(NULL)
	, m_btnCancel(NULL)
	, m_timer(this, ID_MTRAIN_TIMER)
	, m_phase(0)
	, m_phaseStartMs(0)
	, m_restored(false)
	, m_posX(0.0f)
	, m_posY(0.0f)
	, m_peakLeft(0.0f)
	, m_peakRight(0.0f)
	, m_peakUp(0.0f)
	, m_peakDown(0.0f)
	, m_crossLeftY(0.0f)
	, m_crossRightY(0.0f)
	, m_crossUpX(0.0f)
	, m_crossDownX(0.0f)
{
	wxBoxSizer* mainSizer = new wxBoxSizer(wxVERTICAL);

	wxStaticText* intro = new wxStaticText(this, wxID_ANY,
		_("Follow the 5 short steps below (~15 seconds total).\nMove your head only within your comfortable range."));
	mainSizer->Add(intro, 0, wxALL | wxEXPAND, 12);

	m_instructionText = new wxStaticText(this, wxID_ANY, wxEmptyString,
		wxDefaultPosition, wxSize(400, -1), wxALIGN_CENTER_HORIZONTAL | wxST_NO_AUTORESIZE);
	wxFont boldFont = m_instructionText->GetFont();
	boldFont.SetPointSize(boldFont.GetPointSize() + 2);
	boldFont.SetWeight(wxFONTWEIGHT_BOLD);
	m_instructionText->SetFont(boldFont);
	mainSizer->Add(m_instructionText, 0, wxLEFT | wxRIGHT | wxTOP | wxEXPAND, 12);

	m_gauge = new wxGauge(this, wxID_ANY, TOTAL_PHASES * 100, wxDefaultPosition, wxSize(400, 22), wxGA_HORIZONTAL | wxGA_SMOOTH);
	mainSizer->Add(m_gauge, 0, wxALL | wxEXPAND, 12);

	m_statusText = new wxStaticText(this, wxID_ANY, wxEmptyString,
		wxDefaultPosition, wxSize(400, -1), wxALIGN_CENTER_HORIZONTAL | wxST_NO_AUTORESIZE);
	mainSizer->Add(m_statusText, 0, wxLEFT | wxRIGHT | wxBOTTOM | wxEXPAND, 12);

	m_btnCancel = new wxButton(this, ID_MTRAIN_CANCEL, _("&Cancel"));
	mainSizer->Add(m_btnCancel, 0, wxALIGN_RIGHT | wxRIGHT | wxBOTTOM, 12);

	SetSizerAndFit(mainSizer);
	CentreOnParent();

	Bind(wxEVT_TIMER, &WMotionTrainDialog::OnTimer, this, ID_MTRAIN_TIMER);
	Bind(wxEVT_BUTTON, &WMotionTrainDialog::OnCancelClick, this, ID_MTRAIN_CANCEL);
	Bind(wxEVT_CLOSE_WINDOW, &WMotionTrainDialog::OnCloseWindow, this);

	wxGetApp().GetController().SetMotionTrainMode(true);
	m_phase = 0;
	m_phaseStartMs = CTimeUtil::GetMiliCount();
	UpdatePhaseUI();
	m_timer.Start(100);
}

WMotionTrainDialog::~WMotionTrainDialog()
{
	m_timer.Stop();
	RestoreMode();
}

void WMotionTrainDialog::RestoreMode()
{
	if (!m_restored) {
		m_restored = true;
		wxGetApp().GetController().SetMotionTrainMode(false);
	}
}

void WMotionTrainDialog::UpdatePhaseUI()
{
	switch (m_phase) {
	case 0:
		m_instructionText->SetLabel(_("Step 1/5: Keep your head still at CENTER"));
		break;
	case 1:
		m_instructionText->SetLabel(_("Step 2/5: Move comfortably LEFT and back"));
		break;
	case 2:
		m_instructionText->SetLabel(_("Step 3/5: Move comfortably RIGHT and back"));
		break;
	case 3:
		m_instructionText->SetLabel(_("Step 4/5: Tilt comfortably UP and back"));
		break;
	case 4:
	default:
		m_instructionText->SetLabel(_("Step 5/5: Tilt comfortably DOWN and back"));
		break;
	}
}

void WMotionTrainDialog::OnTimer(wxTimerEvent& WXUNUSED(event))
{
	std::vector< std::pair<float, float> > samples;
	wxGetApp().GetController().PopMotionTrainSamples(samples);

	for (size_t i = 0; i < samples.size(); ++i) {
		float vx = samples[i].first;
		float vy = samples[i].second;

		if (m_phase == 0) {
			m_restSamples.push_back(samples[i]);
		}
		else {
			m_posX += vx;
			m_posY += vy;

			if (m_phase == 1 && m_posX < -m_peakLeft) {
				m_peakLeft = -m_posX;
				m_crossLeftY = m_posY;
			}
			else if (m_phase == 2 && m_posX > m_peakRight) {
				m_peakRight = m_posX;
				m_crossRightY = m_posY;
			}
			else if (m_phase == 3 && m_posY < -m_peakUp) {
				m_peakUp = -m_posY;
				m_crossUpX = m_posX;
			}
			else if (m_phase == 4 && m_posY > m_peakDown) {
				m_peakDown = m_posY;
				m_crossDownX = m_posX;
			}
		}
	}

	unsigned long now = CTimeUtil::GetMiliCount();
	unsigned long elapsed = (now >= m_phaseStartMs) ? (now - m_phaseStartMs) : 0UL;
	int phasePct = (int)((elapsed * 100UL) / PHASE_DURATION_MS);
	if (phasePct > 100) phasePct = 100;

	if (m_gauge) {
		m_gauge->SetValue(m_phase * 100 + phasePct);
	}
	if (m_statusText) {
		int secsLeft = (int)((PHASE_DURATION_MS > elapsed ? (PHASE_DURATION_MS - elapsed) : 0UL) / 1000UL) + 1;
		if (secsLeft > 3) secsLeft = 3;
		m_statusText->SetLabel(wxString::Format(_("Hold/perform motion... %d s remaining"), secsLeft));
	}

	if (elapsed >= PHASE_DURATION_MS) {
		++m_phase;
		m_posX = 0.0f;
		m_posY = 0.0f;
		m_phaseStartMs = CTimeUtil::GetMiliCount();

		if (m_phase >= TOTAL_PHASES) {
			m_timer.Stop();
			FinishTraining();
			RestoreMode();
			EndModal(wxID_OK);
		}
		else {
			UpdatePhaseUI();
		}
	}
}

void WMotionTrainDialog::FinishTraining()
{
	CPointerAction& pa = wxGetApp().GetController().GetPointerAction();

	// 1. Estimate resting micro-tremor -> suggest EasyStop deadzone (1..4)
	if (m_restSamples.size() >= 5) {
		double sumX = 0.0, sumY = 0.0;
		for (size_t i = 0; i < m_restSamples.size(); ++i) {
			sumX += m_restSamples[i].first;
			sumY += m_restSamples[i].second;
		}
		double meanX = sumX / (double)m_restSamples.size();
		double meanY = sumY / (double)m_restSamples.size();
		double var = 0.0;
		for (size_t i = 0; i < m_restSamples.size(); ++i) {
			double dx = m_restSamples[i].first - meanX;
			double dy = m_restSamples[i].second - meanY;
			var += dx * dx + dy * dy;
		}
		double stdMag = std::sqrt(var / (double)m_restSamples.size());
		int suggestedEasyStop = (int)(stdMag * 2.0 + 0.5);
		if (suggestedEasyStop < 1) suggestedEasyStop = 1;
		if (suggestedEasyStop > 4) suggestedEasyStop = 4;
		pa.SetEasyStopValue((unsigned int)suggestedEasyStop);
	}

	// 2. Compute asymmetric directional gains normalized to horizontal/vertical mean
	float avgH = 0.5f * (m_peakLeft + m_peakRight);
	float avgV = 0.5f * (m_peakUp + m_peakDown);
	float gl = (m_peakLeft  > 2.0f && avgH > 2.0f) ? ClampVal(avgH / m_peakLeft,  0.5f, 2.0f) : 1.0f;
	float gr = (m_peakRight > 2.0f && avgH > 2.0f) ? ClampVal(avgH / m_peakRight, 0.5f, 2.0f) : 1.0f;
	float gu = (m_peakUp    > 2.0f && avgV > 2.0f) ? ClampVal(avgV / m_peakUp,    0.5f, 2.0f) : 1.0f;
	float gd = (m_peakDown  > 2.0f && avgV > 2.0f) ? ClampVal(avgV / m_peakDown,  0.5f, 2.0f) : 1.0f;

	// 3. Estimate mild cross-axis decoupling (head tilt during turn)
	float tiltFromH = 0.0f;
	int countH = 0;
	if (m_peakLeft > 5.0f) {
		tiltFromH += (m_crossLeftY / (-m_peakLeft));
		++countH;
	}
	if (m_peakRight > 5.0f) {
		tiltFromH += (m_crossRightY / m_peakRight);
		++countH;
	}
	float crossYX = (countH > 0) ? ClampVal(-(tiltFromH / (float)countH), -0.30f, 0.30f) : 0.0f;

	float tiltFromV = 0.0f;
	int countV = 0;
	if (m_peakUp > 5.0f) {
		tiltFromV += (m_crossUpX / (-m_peakUp));
		++countV;
	}
	if (m_peakDown > 5.0f) {
		tiltFromV += (m_crossDownX / m_peakDown);
		++countV;
	}
	float crossXY = (countV > 0) ? ClampVal(-(tiltFromV / (float)countV), -0.30f, 0.30f) : 0.0f;

	pa.SetTrainedMotionParams(gl, gr, gu, gd, crossXY, crossYX);
	pa.SetTrainedMotionEnabled(true);
}

void WMotionTrainDialog::OnCancelClick(wxCommandEvent& WXUNUSED(event))
{
	m_timer.Stop();
	RestoreMode();
	EndModal(wxID_CANCEL);
}

void WMotionTrainDialog::OnCloseWindow(wxCloseEvent& WXUNUSED(event))
{
	m_timer.Stop();
	RestoreMode();
	EndModal(wxID_CANCEL);
}
