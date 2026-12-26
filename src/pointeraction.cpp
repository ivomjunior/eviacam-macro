/////////////////////////////////////////////////////////////////////////////
// Name:        pointeraction.cpp
// Purpose:  
// Author:      Cesar Mauri Loba (cesar at crea-si dot com)
// Modified by:
// Created:
// Copyright:   (C) 2008-12 Cesar Mauri Loba - CREA Software Systems
// 
//  This program is free software: you can redistribute it and/or modify
//  it under the terms of the GNU General Public License as published by
//  the Free Software Foundation, either version 3 of the License, or
//  (at your option) any later version.
//
//  This program is distributed in the hope that it will be useful,
//  but WITHOUT ANY WARRANTY; without even the implied warranty of
//  MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
//  GNU General Public License for more details.
//
//  You should have received a copy of the GNU General Public License
//  along with this program.  If not, see <http://www.gnu.org/licenses/>.
/////////////////////////////////////////////////////////////////////////////
#include "pointeraction.h"
#include "dwellclick.h"
#include "gestureclick.h"
#include "paths.h"

#include <wx/stdpaths.h>
#include <wx/sound.h>
#include <wx/msgdlg.h>
#include <fstream>
#include <cmath>
#include <cstdint>

namespace {

bool LoadRawFileBytes(const wxString& path, std::vector<unsigned char>& out)
{
	out.clear();
	std::ifstream ifs(path.mb_str(wxConvFile), std::ios::binary | std::ios::ate);
	if (!ifs.is_open()) return false;
	std::streamsize sz = ifs.tellg();
	if (sz <= 0) return false;
	out.resize((size_t)sz);
	ifs.seekg(0, std::ios::beg);
	return (bool)ifs.read(reinterpret_cast<char*>(out.data()), sz);
}

uint16_t ReadLE16(const unsigned char* p)
{
	return (uint16_t)((uint16_t)p[0] | ((uint16_t)p[1] << 8));
}

uint32_t ReadLE32(const unsigned char* p)
{
	return (uint32_t)p[0]
		| ((uint32_t)p[1] << 8)
		| ((uint32_t)p[2] << 16)
		| ((uint32_t)p[3] << 24);
}

void WriteLE16(unsigned char* p, uint16_t v)
{
	p[0] = (unsigned char)(v & 0xFF);
	p[1] = (unsigned char)((v >> 8) & 0xFF);
}

wxSound* CreateScaledWavSound(const std::vector<unsigned char>& rawWav, unsigned int volumePct)
{
	if (rawWav.size() < 44 || volumePct == 0) return NULL;
	if (volumePct > 100) volumePct = 100;

	std::vector<unsigned char> buf = rawWav;
	if (buf[0] != 'R' || buf[1] != 'I' || buf[2] != 'F' || buf[3] != 'F' ||
		buf[8] != 'W' || buf[9] != 'A' || buf[10] != 'V' || buf[11] != 'E') {
		return NULL;
	}

	uint16_t audioFormat = 0;
	uint16_t bitsPerSample = 0;
	const float gain = (float)volumePct / 100.0f;

	size_t pos = 12;
	while (pos + 8 <= buf.size()) {
		const unsigned char* id = buf.data() + pos;
		uint32_t chunkSize = ReadLE32(buf.data() + pos + 4);
		size_t dataStart = pos + 8;
		if (dataStart + chunkSize > buf.size()) break;

		if (id[0] == 'f' && id[1] == 'm' && id[2] == 't' && id[3] == ' ' && chunkSize >= 16) {
			audioFormat = ReadLE16(buf.data() + dataStart);
			bitsPerSample = ReadLE16(buf.data() + dataStart + 14);
		}
		else if (id[0] == 'd' && id[1] == 'a' && id[2] == 't' && id[3] == 'a') {
			if (audioFormat == 1 && volumePct < 100) {
				if (bitsPerSample == 16) {
					for (size_t i = dataStart; i + 2 <= dataStart + chunkSize; i += 2) {
						int16_t sample = (int16_t)ReadLE16(buf.data() + i);
						long scaled = std::lround((float)sample * gain);
						if (scaled < -32768L) scaled = -32768L;
						if (scaled > 32767L) scaled = 32767L;
						WriteLE16(buf.data() + i, (uint16_t)(int16_t)scaled);
					}
				}
				else if (bitsPerSample == 8) {
					for (size_t i = dataStart; i < dataStart + chunkSize; ++i) {
						long scaled = std::lround(((int)buf[i] - 128) * gain) + 128L;
						if (scaled < 0L) scaled = 0L;
						if (scaled > 255L) scaled = 255L;
						buf[i] = (unsigned char)scaled;
					}
				}
			}
		}

		size_t advance = ((size_t)chunkSize + 1U) & ~((size_t)1U);
		if (dataStart + advance <= pos) break;
		pos = dataStart + advance;
	}

	wxSound* snd = new wxSound();
	if (!snd->Create(buf.size(), buf.data())) {
		delete snd;
		return NULL;
	}
	return snd;
}

} // anonymous namespace


CPointerAction::CPointerAction() 
: m_enabled(false)
, m_beepVolume(25)
, m_pClickSound(NULL)
, m_pLeftUpClickSound(NULL)
{
	LoadRawFileBytes(eviacam::GetDataDir() + _T("/click.wav"), m_clickWavRaw);
	LoadRawFileBytes(eviacam::GetDataDir() + _T("/click2.wav"), m_leftUpWavRaw);

#if defined(__WXGTK__)
	m_pMouseControl= new CMouseControl ((void *) wxGetDisplay());
#else
	m_pMouseControl= new CMouseControl ();
#endif
	m_pDwellClick= new CDwellClick (*m_pMouseControl);
	m_pGestureClick= new CGestureClick (*m_pMouseControl);
	
	InitDefaults ();
}

CPointerAction::~CPointerAction ()
{
	delete m_pGestureClick;
	m_pGestureClick= NULL;
	delete m_pDwellClick;
	m_pDwellClick= NULL;
	delete m_pMouseControl;
	m_pMouseControl= NULL;
	{
		wxCriticalSectionLocker lock(m_soundCs);
		delete m_pClickSound;
		m_pClickSound= NULL;
		delete m_pLeftUpClickSound;
		m_pLeftUpClickSound= NULL;
	}
}

void CPointerAction::RebuildBeepSounds()
{
	wxSound* newClick = CreateScaledWavSound(m_clickWavRaw, m_beepVolume);
	wxSound* newLeftUp = CreateScaledWavSound(m_leftUpWavRaw, m_beepVolume);

	wxSound* oldClick = NULL;
	wxSound* oldLeftUp = NULL;
	{
		wxCriticalSectionLocker lock(m_soundCs);
		oldClick = m_pClickSound;
		oldLeftUp = m_pLeftUpClickSound;
		m_pClickSound = newClick;
		m_pLeftUpClickSound = newLeftUp;
	}
	delete oldClick;
	delete oldLeftUp;
}

void CPointerAction::SetBeepVolume(unsigned int value)
{
	if (value > 100) value = 100;
	m_beepVolume = value;
	RebuildBeepSounds();
}

void CPointerAction::PlayBeepPreview()
{
	wxCriticalSectionLocker lock(m_soundCs);
	if (m_beepOnClick && m_beepVolume > 0 && m_pClickSound) {
		m_pClickSound->Play(wxSOUND_ASYNC);
	}
}

// Configuration methods
void CPointerAction::InitDefaults()
{
	// General attributes
	SetXSpeed (10);
	SetYSpeed (10);
	SetAcceleration (2);
	SetClickMode (CPointerAction::DWELL);
	SetBeepOnClick (true);
	SetBeepVolume (25);
	SetSmoothness (2);
	SetEasyStopValue (1); 
	SetWrapPointer(false);
	SetSendActionWait(0);
	ResetTrainedMotion();
	
	// Workspace limits
	SetRestrictedWorkingArea (false);
	SetTopWorkspace(1);
	SetLeftWorkspace(1);
	SetRightWorkspace(1);
	SetBottomWorkspace(1);
}

void CPointerAction::WriteProfileData(wxConfigBase* pConfObj)
{
	pConfObj->SetPath (_T("pointerAction"));

	pConfObj->Write(_T("xSpeed"), (int) GetXSpeed());
	pConfObj->Write(_T("ySpeed"), (int) GetYSpeed());
	pConfObj->Write(_T("acceleration"), (int) GetAcceleration());
	pConfObj->Write(_T("smoothness"), (int) GetSmoothness());
	pConfObj->Write(_T("easyStop"), (int) GetEasyStopValue());
	pConfObj->Write(_T("enabledWorkspace"), (bool) GetRestrictedWorkingArea());
	pConfObj->Write(_T("topWorkspace"), (int) GetTopWorkspace());
	pConfObj->Write(_T("leftWorkspace"), (int) GetLeftWorkspace());
	pConfObj->Write(_T("rightWorkspace"), (int) GetRightWorkspace());
	pConfObj->Write(_T("bottomWorkspace"), (int) GetBottomWorkspace());	
	pConfObj->Write(_T("enabledWrapPointer"), (bool) GetWrapPointer());
	pConfObj->Write(_T("clickMode"), (int) GetClickMode());
	pConfObj->Write(_T("beepOnClick"), (bool) GetBeepOnClick());
	pConfObj->Write(_T("beepVolume"), (int) GetBeepVolume());
	pConfObj->Write(_T("sendActionWait"), (int) GetSendActionWait());

	float gl = 1.0f, gr = 1.0f, gu = 1.0f, gd = 1.0f, cxy = 0.0f, cyx = 0.0f;
	GetTrainedMotionParams(gl, gr, gu, gd, cxy, cyx);
	pConfObj->Write(_T("trainedMotionEnabled"), (bool)GetTrainedMotionEnabled());
	pConfObj->Write(_T("gainLeft"), (double)gl);
	pConfObj->Write(_T("gainRight"), (double)gr);
	pConfObj->Write(_T("gainUp"), (double)gu);
	pConfObj->Write(_T("gainDown"), (double)gd);
	pConfObj->Write(_T("crossXY"), (double)cxy);
	pConfObj->Write(_T("crossYX"), (double)cyx);

	m_pDwellClick->WriteProfileData(pConfObj);
	m_pGestureClick->WriteProfileData(pConfObj);

	pConfObj->SetPath (_T(".."));
}

void CPointerAction::ReadProfileData(wxConfigBase* pConfObj)
{
	int val;
	bool valb;

	pConfObj->SetPath (_T("pointerAction"));

	if (pConfObj->Read(_T("xSpeed"), &val))	SetXSpeed(val);
	if (pConfObj->Read(_T("ySpeed"), &val))	SetYSpeed(val);
	if (pConfObj->Read(_T("acceleration"), &val)) SetAcceleration(val);
	if (pConfObj->Read(_T("smoothness"), &val)) SetSmoothness(val);
	if (pConfObj->Read(_T("easyStop"), &val)) SetEasyStopValue(val);
	if (pConfObj->Read(_T("enabledWorkspace"), &valb)) SetRestrictedWorkingArea(valb);
	if (pConfObj->Read(_T("enabledWrapPointer"), &valb)) SetWrapPointer(valb);
	if (pConfObj->Read(_T("topWorkspace"), &val)) SetTopWorkspace(val);
	if (pConfObj->Read(_T("leftWorkspace"), &val)) SetLeftWorkspace(val);
	if (pConfObj->Read(_T("rightWorkspace"), &val)) SetRightWorkspace(val);
	if (pConfObj->Read(_T("bottomWorkspace"), &val)) SetBottomWorkspace(val);
	if (pConfObj->Read(_T("clickMode"), &val)) SetClickMode((CPointerAction::EClickMode) val);
	pConfObj->Read(_T("beepOnClick"), &m_beepOnClick);
	if (pConfObj->Read(_T("beepVolume"), &val)) SetBeepVolume((unsigned int)(val < 0 ? 0 : val));
	else SetBeepVolume(25);
	if (pConfObj->Read(_T("sendActionWait"), &val)) SetSendActionWait(val);

	bool trainedEnabled = false;
	double gl = 1.0, gr = 1.0, gu = 1.0, gd = 1.0, cxy = 0.0, cyx = 0.0;
	if (pConfObj->Read(_T("trainedMotionEnabled"), &trainedEnabled)) SetTrainedMotionEnabled(trainedEnabled);
	pConfObj->Read(_T("gainLeft"), &gl, 1.0);
	pConfObj->Read(_T("gainRight"), &gr, 1.0);
	pConfObj->Read(_T("gainUp"), &gu, 1.0);
	pConfObj->Read(_T("gainDown"), &gd, 1.0);
	pConfObj->Read(_T("crossXY"), &cxy, 0.0);
	pConfObj->Read(_T("crossYX"), &cyx, 0.0);
	SetTrainedMotionParams((float)gl, (float)gr, (float)gu, (float)gd, (float)cxy, (float)cyx);

	m_pDwellClick->ReadProfileData(pConfObj);
	m_pGestureClick->ReadProfileData(pConfObj);

	pConfObj->SetPath (_T(".."));
}

bool CPointerAction::GetVisualAlerts() const
{
	// This setting affects both dwell and gesture click
	return m_pDwellClick->AreVisualAlertsEnabled() ||
		m_pGestureClick->AreVisualAlertsEnabled();	
}

void CPointerAction::SetVisualAlerts(bool value)
{
	// This setting affects both dwell and gesture click
	m_pDwellClick->EnableVisualAlerts(value);
	m_pGestureClick->EnableVisualAlerts(value);	
}
	
// Common dwell time setting for dwell and gesture click
unsigned int CPointerAction::GetDwellTime() const
{
	// This setting affects both dwell and gesture click
	assert (m_pDwellClick->GetDwellTime()== m_pGestureClick->GetDwellTime());
	return m_pDwellClick->GetDwellTime();		
}

void CPointerAction::SetDwellTime (unsigned int ds)
{
	// This setting affects both dwell and gesture click
	m_pDwellClick->SetDwellTime(ds);
	m_pGestureClick->SetDwellTime(ds);
}

unsigned int CPointerAction::GetDwellToleranceArea() const
{
	// This setting affects both dwell and gesture click
	assert (m_pDwellClick->GetDwellToleranceArea()== 
		m_pGestureClick->GetDwellToleranceArea());
	return m_pDwellClick->GetDwellToleranceArea();
}

void CPointerAction::SetDwellToleranceArea(unsigned int value)
{
	// This setting affects both dwell and gesture click
	m_pDwellClick->SetDwellToleranceArea(value);
	m_pGestureClick->SetDwellToleranceArea(value);
}

float CPointerAction::GetSpeedFactor(unsigned int speed) const
{
	return (float) pow (2.718281828459045235, speed / 6.0);	
}

void CPointerAction::SetAcceleration(unsigned int acceleration)
{
	if (acceleration> 5) acceleration= 5;

	switch (acceleration) {
	case 0: m_pMouseControl->SetRelAcceleration2 (); break;
	case 1: m_pMouseControl->SetRelAcceleration2 (7, 1.5f); break;
	case 2: m_pMouseControl->SetRelAcceleration2 (7, 2.0f); break;
	case 3: m_pMouseControl->SetRelAcceleration2 (7, 1.5f, 14, 2.0f); break;
	case 4: m_pMouseControl->SetRelAcceleration2 (7, 2.0f, 14, 1.5f); break;
	case 5: m_pMouseControl->SetRelAcceleration2 (7, 2.0f, 14, 2.0f); break;
	default: assert (0);
	}

	m_acceleration= acceleration;
}

void CPointerAction::ProcessMotion (float dxSensor, float dySensor)
{
	if (!m_enabled) return;
	
	// Do move.
	int dxPix, dyPix;
	m_pMouseControl->MovePointerRel (dxSensor, dySensor, &dxPix, &dyPix);

	// Get current pointer location
	int xCurr, yCurr;
	m_pMouseControl->GetPointerLocation (xCurr, yCurr);

	mousecmd::mousecmd cmd= mousecmd::CMD_NO_CLICK;

	switch (m_clickMode) {
	case CPointerAction::DWELL:
		// DWell click
		cmd= m_pDwellClick->ProcessMotion
			(dxPix, dyPix, xCurr, yCurr);
		break;
	case CPointerAction::GESTURE:
		// Gesture click
		cmd= m_pGestureClick->ProcessMotion
			(dxPix, dyPix, xCurr, yCurr);
		break;
	case CPointerAction::NONE:
		// Do nothing
		break;
	default:
		assert (false);
	}

	if (cmd!= mousecmd::CMD_NO_CLICK && m_beepOnClick && m_beepVolume > 0) {
		wxCriticalSectionLocker lock(m_soundCs);
		if (cmd== mousecmd::CMD_LEFT_DOWN || cmd== mousecmd::CMD_RIGHT_DOWN) {
			if (m_pLeftUpClickSound) m_pLeftUpClickSound->Play (wxSOUND_ASYNC);
		}
		else {
			if (m_pClickSound) m_pClickSound->Play (wxSOUND_ASYNC);
		}
	}
}

void CPointerAction::SetEnabled(bool value)
{
	if (value!= m_enabled) {
		switch (m_clickMode) {
		case CPointerAction::NONE:
			// Do nothing
			break;
		case CPointerAction::DWELL:
			m_pDwellClick->SetEnabled(value);
			break;
		case CPointerAction::GESTURE:
			m_pGestureClick->SetEnabled(value);
			break;
		default:
			assert (false);
			break;
		}		
		m_enabled= value;
	}
}

// Return true is the change has been applied, or false otherwise
bool CPointerAction::SetClickMode(CPointerAction::EClickMode mode, bool silent, wxWindow* parent)
{
	if (mode!= m_clickMode)	{
		if (!silent) {
			if (mode== CPointerAction::NONE) {
				wxMessageDialog dlg (parent, _("This action will disable eViacam click generation.\nAre you sure?"), _T("Enable Viacam"), wxICON_EXCLAMATION | wxYES_NO );
				if (dlg.ShowModal()!= wxID_YES) return false;
			}
			else {
				wxMessageDialog dlg (parent, _("This action will change the click generation method.\nAre you sure?"), _T("Enable Viacam"), wxICON_EXCLAMATION | wxYES_NO );
				if (dlg.ShowModal()!= wxID_YES) return false;
			}
		}
		
		switch (mode) {
		case CPointerAction::NONE:
			// Disable dwell and gesture click
			m_pGestureClick->SetEnabled(false);
			m_pDwellClick->SetEnabled(false);
			break;
		case CPointerAction::DWELL:
			// disable gesture click if enabled
			m_pGestureClick->SetEnabled(false);			
			// Enable dwell click
			if (m_enabled) m_pDwellClick->SetEnabled(true);
			break;
		case CPointerAction::GESTURE:
			// Enable gesture click
			m_pDwellClick->SetEnabled(false);
			// enable gesture click
			if (m_enabled) m_pGestureClick->SetEnabled(true);
			break;
		default:
			assert (false);
			break;
		}		
		m_clickMode= mode;
	}

	return true;
}

void CPointerAction::ResetCounters()
{
	if (m_pDwellClick) m_pDwellClick->Reset();
	if (m_pGestureClick) m_pGestureClick->Reset();
}
