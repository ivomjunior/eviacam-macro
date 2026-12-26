/////////////////////////////////////////////////////////////////////////////
// Name:        wmotiontraindialog.h
// Purpose:     Guided personalized motion training dialog (Stage 3A)
// Copyright:   (C) 2026 eViacam fork contributors
//
//  This program is free software: you can redistribute it and/or modify
//  it under the terms of the GNU General Public License as published by
//  the Free Software Foundation, either version 3 of the License, or
//  (at your option) any later version.
/////////////////////////////////////////////////////////////////////////////
#ifndef WMOTIONTRAINDIALOG_H
#define WMOTIONTRAINDIALOG_H

#include <wx/dialog.h>
#include <wx/timer.h>
#include <vector>
#include <utility>

class wxStaticText;
class wxGauge;
class wxButton;

class WMotionTrainDialog : public wxDialog
{
public:
	explicit WMotionTrainDialog(wxWindow* parent);
	virtual ~WMotionTrainDialog();

private:
	void OnTimer(wxTimerEvent& event);
	void OnCancelClick(wxCommandEvent& event);
	void OnCloseWindow(wxCloseEvent& event);
	void RestoreMode();
	void FinishTraining();
	void UpdatePhaseUI();

	wxStaticText* m_instructionText;
	wxStaticText* m_statusText;
	wxGauge* m_gauge;
	wxButton* m_btnCancel;
	wxTimer m_timer;

	int m_phase;            // 0=Rest, 1=Left, 2=Right, 3=Up, 4=Down
	unsigned long m_phaseStartMs;
	bool m_restored;

	float m_posX;
	float m_posY;
	float m_peakLeft, m_peakRight, m_peakUp, m_peakDown;
	float m_crossLeftY, m_crossRightY, m_crossUpX, m_crossDownX;
	std::vector< std::pair<float, float> > m_restSamples;
};

#endif // WMOTIONTRAINDIALOG_H
