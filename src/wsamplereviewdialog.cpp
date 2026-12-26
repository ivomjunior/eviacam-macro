/////////////////////////////////////////////////////////////////////////////
// Name:        wsamplereviewdialog.cpp
// Purpose:     View saved face/expression sample photos & selectively retake
// Copyright:   (C) 2026 eViacam fork contributors
//
//  This program is free software: you can redistribute it and/or modify
//  it under the terms of the GNU General Public License as published by
//  the Free Software Foundation, either version 3 of the License, or
//  (at your option) any later version.
/////////////////////////////////////////////////////////////////////////////
#include "wsamplereviewdialog.h"
#include "sampleutils.h"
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
#include <wx/stattext.h>

enum {
	ID_RETAKE_TIMER = 16400,
	ID_RETAKE_CANCEL,
	ID_REVIEW_SELECT_ALL,
	ID_REVIEW_UNSELECT_ALL,
	ID_REVIEW_RETAKE,
	ID_REVIEW_CLOSE,
	ID_REVIEW_CHECK_BASE = 16500
};

// ===========================================================================
// WSampleRetakeDialog
// ===========================================================================

WSampleRetakeDialog::WSampleRetakeDialog(wxWindow* parent, bool isFaceMode,
	const wxString& title, const std::vector<SampleRetakeTask>& tasks)
	: wxDialog(parent, wxID_ANY, title, wxDefaultPosition, wxDefaultSize,
		wxCAPTION | wxSYSTEM_MENU | wxCLOSE_BOX)
	, m_isFaceMode(isFaceMode)
	, m_tasks(tasks)
	, m_preview(NULL)
	, m_instructionText(NULL)
	, m_gauge(NULL)
	, m_statusText(NULL)
	, m_stripScroll(NULL)
	, m_stripSizer(NULL)
	, m_btnCancel(NULL)
	, m_timer(this, ID_RETAKE_TIMER)
	, m_curTask(0)
	, m_inCountdown(true)
	, m_countdownStartMs(0)
	, m_lastCaptureMs(0)
	, m_flashBgUntilMs(0)
	, m_bgFlashing(false)
	, m_wasControllerEnabled(false)
	, m_stateActive(false)
{
	m_origBg = GetBackgroundColour();

	wxBoxSizer* mainSizer = new wxBoxSizer(wxVERTICAL);

	m_preview = new CameraPreviewPanel(this, wxID_ANY, wxSize(320, 240));
	mainSizer->Add(m_preview, 0, wxALIGN_CENTER_HORIZONTAL | wxTOP | wxLEFT | wxRIGHT, 12);

	m_instructionText = new wxStaticText(this, wxID_ANY, wxEmptyString,
		wxDefaultPosition, wxSize(440, -1), wxALIGN_CENTER_HORIZONTAL | wxST_NO_AUTORESIZE);
	wxFont boldFont = m_instructionText->GetFont();
	boldFont.SetPointSize(boldFont.GetPointSize() + 1);
	boldFont.SetWeight(wxFONTWEIGHT_BOLD);
	m_instructionText->SetFont(boldFont);
	mainSizer->Add(m_instructionText, 0, wxLEFT | wxRIGHT | wxTOP | wxEXPAND, 10);

	int maxG = (int)m_tasks.size();
	if (maxG < 1) maxG = 1;
	m_gauge = new wxGauge(this, wxID_ANY, maxG, wxDefaultPosition, wxSize(440, 20), wxGA_HORIZONTAL | wxGA_SMOOTH);
	mainSizer->Add(m_gauge, 0, wxALL | wxEXPAND, 10);

	m_statusText = new wxStaticText(this, wxID_ANY, wxEmptyString,
		wxDefaultPosition, wxSize(440, -1), wxALIGN_CENTER_HORIZONTAL | wxST_NO_AUTORESIZE);
	mainSizer->Add(m_statusText, 0, wxLEFT | wxRIGHT | wxBOTTOM | wxEXPAND, 8);

	m_stripScroll = new wxScrolledWindow(this, wxID_ANY, wxDefaultPosition, wxSize(440, 96), wxHSCROLL);
	m_stripScroll->SetScrollRate(8, 0);
	m_stripSizer = new wxBoxSizer(wxHORIZONTAL);
	m_stripScroll->SetSizer(m_stripSizer);
	mainSizer->Add(m_stripScroll, 0, wxLEFT | wxRIGHT | wxBOTTOM | wxEXPAND, 10);

	m_btnCancel = new wxButton(this, ID_RETAKE_CANCEL, _("&Cancel"));
	mainSizer->Add(m_btnCancel, 0, wxALIGN_RIGHT | wxRIGHT | wxBOTTOM, 12);

	SetSizerAndFit(mainSizer);
	CentreOnParent();

	Bind(wxEVT_TIMER, &WSampleRetakeDialog::OnTimer, this, ID_RETAKE_TIMER);
	Bind(wxEVT_BUTTON, &WSampleRetakeDialog::OnCancelClick, this, ID_RETAKE_CANCEL);
	Bind(wxEVT_CLOSE_WINDOW, &WSampleRetakeDialog::OnCloseWindow, this);

	CViacamController& ctrl = wxGetApp().GetController();
	m_wasControllerEnabled = ctrl.GetEnabled();
	if (m_wasControllerEnabled) {
		ctrl.SetEnabled(false, true);
	}
	ctrl.GetVisionPipeline().SetCaptureModeActive(true);
	m_stateActive = true;

	m_countdownStartMs = CTimeUtil::GetMiliCount();
	if (!m_tasks.empty()) {
		m_instructionText->SetLabel(m_tasks[0].instruction);
		m_statusText->SetLabel(wxString::Format(_("Get ready... %d"), 3));
		m_preview->SetCountdown(3);
	}
	m_timer.Start(50);
}

WSampleRetakeDialog::~WSampleRetakeDialog()
{
	m_timer.Stop();
	RestoreState();
}

void WSampleRetakeDialog::RestoreState()
{
	if (!m_stateActive) return;
	m_stateActive = false;
	CViacamController& ctrl = wxGetApp().GetController();
	ctrl.GetVisionPipeline().SetCaptureModeActive(false);
	if (m_wasControllerEnabled) {
		ctrl.SetEnabled(true, true);
	}
}

void WSampleRetakeDialog::AppendThumbToStrip(const cv::Mat& thumbBgr, const wxString& caption)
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

void WSampleRetakeDialog::OnTimer(wxTimerEvent& WXUNUSED(event))
{
	if (m_curTask >= m_tasks.size()) {
		m_timer.Stop();
		RestoreState();
		EndModal(wxID_OK);
		return;
	}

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

	const SampleRetakeTask& task = m_tasks[m_curTask];
	m_instructionText->SetLabel(task.instruction);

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

	// Capture at 1 photo per second
	if (m_lastCaptureMs != 0 && nowMs >= m_lastCaptureMs && (nowMs - m_lastCaptureMs) < 1000UL) {
		return;
	}

	cv::Mat dataMat;
	cv::Mat thumbBgr;
	cv::Rect faceBox;
	bool ok = m_isFaceMode
		? vp.CaptureFaceSampleNow(dataMat, thumbBgr, faceBox)
		: vp.CaptureExpressionSampleNow(dataMat, thumbBgr, faceBox);

	if (!ok) {
		m_statusText->SetLabel(_("Face not detected - look at camera"));
		m_lastCaptureMs = nowMs - 650UL; // retry soon without stalling
		return;
	}

	// White flash effect on preview and brief dialog pulse
	m_preview->UpdateFrame(frame, faceBox, true);
	m_preview->TriggerFlash(220);
	SetBackgroundColour(*wxWHITE);
	Refresh(false);
	m_bgFlashing = true;
	m_flashBgUntilMs = nowMs + 160UL;

	m_capturedData.push_back(dataMat);
	m_capturedThumbs.push_back(thumbBgr);
	AppendThumbToStrip(thumbBgr, task.label);

	++m_curTask;
	m_lastCaptureMs = nowMs;
	m_gauge->SetValue((int)m_curTask);
	m_statusText->SetLabel(wxString::Format(_("Photo %d of %d..."), (int)m_curTask, (int)m_tasks.size()));

	if (m_curTask >= m_tasks.size()) {
		m_timer.Stop();
		RestoreState();
		EndModal(wxID_OK);
		return;
	}

	// Trigger fresh 3s countdown when moving to a new pose/phase group
	if (m_tasks[m_curTask].groupId != task.groupId) {
		m_inCountdown = true;
		m_countdownStartMs = nowMs;
		m_preview->SetCountdown(3);
	}
}

void WSampleRetakeDialog::OnCancelClick(wxCommandEvent& WXUNUSED(event))
{
	m_timer.Stop();
	RestoreState();
	EndModal(wxID_CANCEL);
}

void WSampleRetakeDialog::OnCloseWindow(wxCloseEvent& WXUNUSED(event))
{
	m_timer.Stop();
	RestoreState();
	EndModal(wxID_CANCEL);
}

// ===========================================================================
// WSampleReviewDialog
// ===========================================================================

WSampleReviewDialog::WSampleReviewDialog(wxWindow* parent, EReviewMode mode, const wxString& exprName)
	: wxDialog(parent, wxID_ANY,
		(mode == MODE_FACE)
			? _("Face Profile Samples")
			: wxString::Format(_("Samples - %s"), exprName.c_str()),
		wxDefaultPosition, wxDefaultSize,
		wxCAPTION | wxSYSTEM_MENU | wxCLOSE_BOX)
	, m_mode(mode)
	, m_exprName(exprName)
	, m_infoText(NULL)
	, m_gridScroll(NULL)
	, m_gridSizer(NULL)
	, m_btnSelectAll(NULL)
	, m_btnUnselectAll(NULL)
	, m_btnRetake(NULL)
	, m_btnClose(NULL)
	, m_statusText(NULL)
{
	wxBoxSizer* mainSizer = new wxBoxSizer(wxVERTICAL);

	m_infoText = new wxStaticText(this, wxID_ANY,
		_("Select the photos you want to replace and click 'Retake selected photos'."));
	mainSizer->Add(m_infoText, 0, wxALL | wxEXPAND, 10);

	m_gridScroll = new wxScrolledWindow(this, wxID_ANY, wxDefaultPosition, wxSize(580, 340), wxVSCROLL);
	m_gridScroll->SetScrollRate(0, 10);
	m_gridSizer = new wxFlexGridSizer(0, 5, 10, 10);
	m_gridScroll->SetSizer(m_gridSizer);
	mainSizer->Add(m_gridScroll, 1, wxLEFT | wxRIGHT | wxBOTTOM | wxEXPAND, 10);

	m_statusText = new wxStaticText(this, wxID_ANY, wxEmptyString);
	mainSizer->Add(m_statusText, 0, wxLEFT | wxRIGHT | wxBOTTOM | wxEXPAND, 8);

	wxBoxSizer* btnRow = new wxBoxSizer(wxHORIZONTAL);
	m_btnSelectAll = new wxButton(this, ID_REVIEW_SELECT_ALL, _("Select all"));
	btnRow->Add(m_btnSelectAll, 0, wxRIGHT, 6);
	m_btnUnselectAll = new wxButton(this, ID_REVIEW_UNSELECT_ALL, _("Unselect all"));
	btnRow->Add(m_btnUnselectAll, 0, wxRIGHT, 10);
	btnRow->AddStretchSpacer(1);
	m_btnRetake = new wxButton(this, ID_REVIEW_RETAKE, _("Retake selected photos"));
	m_btnRetake->Enable(false);
	btnRow->Add(m_btnRetake, 0, wxRIGHT, 8);
	m_btnClose = new wxButton(this, ID_REVIEW_CLOSE, _("Close"));
	btnRow->Add(m_btnClose, 0);
	mainSizer->Add(btnRow, 0, wxLEFT | wxRIGHT | wxBOTTOM | wxEXPAND, 10);

	SetSizerAndFit(mainSizer);
	CentreOnParent();

	Bind(wxEVT_BUTTON, &WSampleReviewDialog::OnSelectAllClick, this, ID_REVIEW_SELECT_ALL);
	Bind(wxEVT_BUTTON, &WSampleReviewDialog::OnUnselectAllClick, this, ID_REVIEW_UNSELECT_ALL);
	Bind(wxEVT_BUTTON, &WSampleReviewDialog::OnRetakeClick, this, ID_REVIEW_RETAKE);
	Bind(wxEVT_BUTTON, &WSampleReviewDialog::OnCloseClick, this, ID_REVIEW_CLOSE);

	RebuildGrid();
}

WSampleReviewDialog::~WSampleReviewDialog()
{
}

void WSampleReviewDialog::RebuildGrid()
{
	m_gridScroll->Freeze();
	m_gridScroll->DestroyChildren();
	m_gridSizer->Clear(false);
	m_items.clear();

	CVisionPipeline& vp = wxGetApp().GetController().GetVisionPipeline();
	CExpressionManager& em = vp.GetExpressionManager();

	if (m_mode == MODE_FACE) {
		int total = (int)vp.GetEnrolledFaceCount();
		if (total == 0) {
			m_statusText->SetLabel(_("No face samples saved yet."));
		}
		for (int i = 0; i < total; ++i) {
			wxString path = vp.GetFaceSampleThumbPath((size_t)i);
			wxBitmap bmp = sampleutils::LoadThumbBitmap(path, 92);

			SampleItem item;
			item.index = (size_t)i;
			item.isNeutral = false;
			item.groupId = sampleutils::GetFacePoseGroup(i, total);
			item.label = wxString::Format(_T("#%d (%s)"), i + 1,
				sampleutils::GetFacePoseLabel(i, total).c_str());

			wxBoxSizer* cell = new wxBoxSizer(wxVERTICAL);
			wxStaticBitmap* sb = new wxStaticBitmap(m_gridScroll, wxID_ANY, bmp);
			cell->Add(sb, 0, wxALIGN_CENTER_HORIZONTAL | wxBOTTOM, 3);

			int chkId = ID_REVIEW_CHECK_BASE + (int)m_items.size();
			wxCheckBox* chkPtr = new wxCheckBox(m_gridScroll, chkId, item.label);
			item.chk = chkPtr;
			chkPtr->Bind(wxEVT_CHECKBOX, &WSampleReviewDialog::OnCheckChanged, this);
			sb->Bind(wxEVT_LEFT_UP, [chkPtr, this](wxMouseEvent&) {
				chkPtr->SetValue(!chkPtr->GetValue());
				UpdateRetakeButtonState();
			});
			cell->Add(item.chk, 0, wxALIGN_CENTER_HORIZONTAL);

			m_gridSizer->Add(cell, 0, wxALL | wxALIGN_CENTER_HORIZONTAL, 4);
			m_items.push_back(item);
		}
	}
	else {
		int nCount = 0, eCount = 0;
		em.GetCustomSampleCounts(m_exprName, nCount, eCount);
		if (nCount == 0 && eCount == 0) {
			m_statusText->SetLabel(_("This expression was trained before photo storage was added. Train it again to save photos."));
		}
		for (int i = 0; i < nCount; ++i) {
			wxString path = em.GetCustomSampleThumbPath(m_exprName, true, (size_t)i);
			wxBitmap bmp = sampleutils::LoadThumbBitmap(path, 92);

			SampleItem item;
			item.index = (size_t)i;
			item.isNeutral = true;
			item.groupId = 0;
			item.label = wxString::Format(_("Neutral #%d"), i + 1);

			wxBoxSizer* cell = new wxBoxSizer(wxVERTICAL);
			wxStaticBitmap* sb = new wxStaticBitmap(m_gridScroll, wxID_ANY, bmp);
			cell->Add(sb, 0, wxALIGN_CENTER_HORIZONTAL | wxBOTTOM, 3);

			int chkId = ID_REVIEW_CHECK_BASE + (int)m_items.size();
			wxCheckBox* chkPtr = new wxCheckBox(m_gridScroll, chkId, item.label);
			item.chk = chkPtr;
			chkPtr->Bind(wxEVT_CHECKBOX, &WSampleReviewDialog::OnCheckChanged, this);
			sb->Bind(wxEVT_LEFT_UP, [chkPtr, this](wxMouseEvent&) {
				chkPtr->SetValue(!chkPtr->GetValue());
				UpdateRetakeButtonState();
			});
			cell->Add(item.chk, 0, wxALIGN_CENTER_HORIZONTAL);

			m_gridSizer->Add(cell, 0, wxALL | wxALIGN_CENTER_HORIZONTAL, 4);
			m_items.push_back(item);
		}
		for (int i = 0; i < eCount; ++i) {
			wxString path = em.GetCustomSampleThumbPath(m_exprName, false, (size_t)i);
			wxBitmap bmp = sampleutils::LoadThumbBitmap(path, 92);

			SampleItem item;
			item.index = (size_t)i;
			item.isNeutral = false;
			item.groupId = 1;
			item.label = wxString::Format(_("Expression #%d"), i + 1);

			wxBoxSizer* cell = new wxBoxSizer(wxVERTICAL);
			wxStaticBitmap* sb = new wxStaticBitmap(m_gridScroll, wxID_ANY, bmp);
			cell->Add(sb, 0, wxALIGN_CENTER_HORIZONTAL | wxBOTTOM, 3);

			int chkId = ID_REVIEW_CHECK_BASE + (int)m_items.size();
			wxCheckBox* chkPtr = new wxCheckBox(m_gridScroll, chkId, item.label);
			item.chk = chkPtr;
			chkPtr->Bind(wxEVT_CHECKBOX, &WSampleReviewDialog::OnCheckChanged, this);
			sb->Bind(wxEVT_LEFT_UP, [chkPtr, this](wxMouseEvent&) {
				chkPtr->SetValue(!chkPtr->GetValue());
				UpdateRetakeButtonState();
			});
			cell->Add(item.chk, 0, wxALIGN_CENTER_HORIZONTAL);

			m_gridSizer->Add(cell, 0, wxALL | wxALIGN_CENTER_HORIZONTAL, 4);
			m_items.push_back(item);
		}
	}

	m_gridScroll->FitInside();
	m_gridScroll->Layout();
	m_gridScroll->Thaw();
	UpdateRetakeButtonState();
}

void WSampleReviewDialog::UpdateRetakeButtonState()
{
	bool any = false;
	for (size_t i = 0; i < m_items.size(); ++i) {
		if (m_items[i].chk && m_items[i].chk->GetValue()) {
			any = true;
			break;
		}
	}
	if (m_btnRetake) m_btnRetake->Enable(any);
	if (m_btnSelectAll) m_btnSelectAll->Enable(!m_items.empty());
	if (m_btnUnselectAll) m_btnUnselectAll->Enable(any);
}

void WSampleReviewDialog::OnCheckChanged(wxCommandEvent& WXUNUSED(event))
{
	UpdateRetakeButtonState();
}

void WSampleReviewDialog::OnSelectAllClick(wxCommandEvent& WXUNUSED(event))
{
	for (size_t i = 0; i < m_items.size(); ++i) {
		if (m_items[i].chk) m_items[i].chk->SetValue(true);
	}
	UpdateRetakeButtonState();
}

void WSampleReviewDialog::OnUnselectAllClick(wxCommandEvent& WXUNUSED(event))
{
	for (size_t i = 0; i < m_items.size(); ++i) {
		if (m_items[i].chk) m_items[i].chk->SetValue(false);
	}
	UpdateRetakeButtonState();
}

void WSampleReviewDialog::OnRetakeClick(wxCommandEvent& WXUNUSED(event))
{
	CVisionPipeline& vp = wxGetApp().GetController().GetVisionPipeline();
	CExpressionManager& em = vp.GetExpressionManager();

	std::vector<SampleRetakeTask> tasks;
	int totalFace = (int)vp.GetEnrolledFaceCount();

	for (size_t i = 0; i < m_items.size(); ++i) {
		if (!m_items[i].chk || !m_items[i].chk->GetValue()) continue;
		SampleRetakeTask t;
		t.index = m_items[i].index;
		t.isNeutral = m_items[i].isNeutral;
		t.groupId = m_items[i].groupId;
		t.label = m_items[i].label;
		if (m_mode == MODE_FACE) {
			t.instruction = sampleutils::GetFacePoseInstruction((int)t.index, totalFace);
		}
		else if (t.isNeutral) {
			t.instruction = _("Keep your face NEUTRAL and still");
		}
		else {
			t.instruction = wxString::Format(_("HOLD the expression '%s'!"), m_exprName.c_str());
		}
		tasks.push_back(t);
	}

	if (tasks.empty()) return;

	wxString title = (m_mode == MODE_FACE)
		? _("Retake Face Samples")
		: wxString::Format(_("Retake Samples - %s"), m_exprName.c_str());

	WSampleRetakeDialog dlg(this, (m_mode == MODE_FACE), title, tasks);
	if (dlg.ShowModal() != wxID_OK) return;

	const std::vector<cv::Mat>& data = dlg.GetCapturedData();
	const std::vector<cv::Mat>& thumbs = dlg.GetCapturedThumbs();
	if (data.size() != tasks.size()) return;

	if (m_mode == MODE_FACE) {
		std::vector<size_t> idxs;
		for (size_t i = 0; i < tasks.size(); ++i) idxs.push_back(tasks[i].index);
		vp.ReplaceEnrolledFaceSamples(idxs, data, thumbs);
		m_statusText->SetLabel(wxString::Format(_("Replaced %lu photo(s) successfully."), (unsigned long)idxs.size()));
	}
	else {
		std::vector<size_t> nIdx, eIdx;
		std::vector<cv::Mat> nFeat, nThumb, eFeat, eThumb;
		for (size_t i = 0; i < tasks.size(); ++i) {
			if (tasks[i].isNeutral) {
				nIdx.push_back(tasks[i].index);
				nFeat.push_back(data[i]);
				nThumb.push_back(thumbs[i]);
			}
			else {
				eIdx.push_back(tasks[i].index);
				eFeat.push_back(data[i]);
				eThumb.push_back(thumbs[i]);
			}
		}
		if (em.ReplaceCustomExpressionSamples(m_exprName, nIdx, nFeat, nThumb, eIdx, eFeat, eThumb)) {
			m_statusText->SetLabel(wxString::Format(_("Replaced %lu photo(s) successfully."), (unsigned long)tasks.size()));
		}
		else {
			m_statusText->SetLabel(_("Could not update: not enough contrast from neutral face."));
		}
	}

	RebuildGrid();
}

void WSampleReviewDialog::OnCloseClick(wxCommandEvent& WXUNUSED(event))
{
	EndModal(wxID_OK);
}
