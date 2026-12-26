/////////////////////////////////////////////////////////////////////////////
// Name:        expressionmanager.h
// Purpose:     Optional facial expression & head-tilt key trigger manager
// Copyright:   (C) 2026 eViacam fork contributors
//
//  This program is free software: you can redistribute it and/or modify
//  it under the terms of the GNU General Public License as published by
//  the Free Software Foundation, either version 3 of the License, or
//  (at your option) any later version.
/////////////////////////////////////////////////////////////////////////////
#ifndef EXPRESSIONMANAGER_H
#define EXPRESSIONMANAGER_H

#include "configbase.h"
#include "keyboardcode.h"
#include "faceidentity.h"

#include <opencv2/core/mat.hpp>
#include <opencv2/dnn.hpp>
#include <wx/thread.h>
#include <string>
#include <vector>

enum EExpressionType {
	EXPR_SURPRISED = 0, // Open mouth / raised brows (FER idx 6)
	EXPR_HAPPY,         // Smile (FER idx 3)
	EXPR_ANGRY,         // Frown / angry (FER idx 0)
	EXPR_SAD,           // Sad (FER idx 5)
	EXPR_FEARFUL,       // Wide eyes (FER idx 2)
	EXPR_DISGUST,       // Grimace (FER idx 1)
	EXPR_TILT_LEFT,     // Head tilt left (YuNet landmarks)
	EXPR_TILT_RIGHT,    // Head tilt right (YuNet landmarks)
	EXPR_COUNT
};

enum EExprActionMode {
	EXPR_MODE_TAP = 0,
	EXPR_MODE_HOLD,
	EXPR_MODE_TOGGLE
};

struct ExpressionRule {
	static const unsigned int MAX_KEYS = 3;

	EExpressionType expression;
	KeyboardCode keys[MAX_KEYS];
	unsigned int keyCount;
	EExprActionMode mode;
	unsigned int minConfidencePct; // 50..95
	unsigned int holdMs;           // 100..2000
	unsigned int cooldownMs;       // 200..5000

	// Runtime state
	bool active;
	bool triggeredThisHold;
	unsigned long detectStartMs;
	unsigned long lastTriggerMs;

	ExpressionRule()
		: expression(EXPR_SURPRISED)
		, keyCount(1)
		, mode(EXPR_MODE_TAP)
		, minConfidencePct(65)
		, holdMs(350)
		, cooldownMs(700)
		, active(false)
		, triggeredThisHold(false)
		, detectStartMs(0)
		, lastTriggerMs(0)
	{
	}
};

class CExpressionManager : public CConfigBase {
public:
	CExpressionManager();
	~CExpressionManager();

	bool LoadModel(const std::string& ferPath);
	bool HasModel() const { return m_hasModel; }

	bool GetEnabled() const;
	void SetEnabled(bool enabled);

	void SetStopping(bool stopping);

	size_t GetCount() const;
	std::vector<ExpressionRule> GetRulesCopy() const;

	void AddRule(const ExpressionRule& rule);
	void RemoveRule(size_t index);
	void SetRuleExpression(size_t index, EExpressionType expr);
	void SetRuleKeyCount(size_t index, unsigned int keyCount);
	void SetRuleKey(size_t index, unsigned int slot, const KeyboardCode& key);
	void SetRuleMode(size_t index, EExprActionMode mode);
	void SetRuleConfidence(size_t index, unsigned int pct);
	void SetRuleHoldMs(size_t index, unsigned int holdMs);

	void ProcessFace(const cv::Mat& bgrImage, const DetectedFace& face);
	void ReleaseAll();

	void GetLiveStatus(wxString& labelOut, int& confPctOut, float& tiltDegOut, bool& validOut) const;

	static wxString GetExpressionName(EExpressionType expr);

	// CConfigBase
	virtual void InitDefaults();
	virtual void ReadProfileData(wxConfigBase* pConfObj);
	virtual void WriteProfileData(wxConfigBase* pConfObj);

private:
	void DispatchComboAsync(const std::vector<KeyboardCode>& keys, bool down, bool tap);
	void ReleaseRuleLocked(ExpressionRule& rule, std::vector<KeyboardCode>& toRelease);

	mutable wxCriticalSection m_cs;
	cv::dnn::Net m_net;
	bool m_hasModel;
	bool m_enabled;
	bool m_stopping;

	std::vector<ExpressionRule> m_rules;

	// Live feedback for Configuration UI
	wxString m_liveLabel;
	int m_liveConfPct;
	float m_liveTiltDeg;
	bool m_liveValid;
};

#endif // EXPRESSIONMANAGER_H
