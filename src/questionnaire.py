"""10-item questionnaire (inspired by UPDRS and the Voice Handicap Index). Rule-based, no training."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score, roc_auc_score

from . import config

OPTIONS = {0: "Never / Normal", 1: "Slight", 2: "Mild", 3: "Moderate", 4: "Severe"}
OPTIONS_HI = {0: "कभी नहीं / सामान्य", 1: "थोड़ा", 2: "हल्का", 3: "मध्यम", 4: "गंभीर"}

QUESTIONS = [
    ("Thinking_Memory", "Thinking & Memory",
     "Do you feel your memory or thinking has become weaker or slower than before?",
     "क्या आपको लगता है कि आपकी याददाश्त या सोचने की क्षमता पहले से कमज़ोर या धीमी हो गई है?"),
    ("Mood", "Mood",
     "Have you been feeling low, sad, or less interested in things for a long time?",
     "क्या आप लंबे समय से उदास, दुखी या चीज़ों में कम रुचि महसूस कर रहे हैं?"),
    ("Motivation", "Motivation",
     "Do you feel less motivated to start or continue daily activities?",
     "क्या आप रोज़मर्रा के काम शुरू करने या जारी रखने के लिए कम प्रेरित महसूस करते हैं?"),
    ("Saliva", "Saliva",
     "Do you have excess saliva or drooling, especially at night or during the day?",
     "क्या आपके मुँह में ज़्यादा लार बनती है या लार टपकती है, खासकर रात में या दिन में?"),
    ("Swallowing", "Swallowing",
     "Do you have difficulty swallowing food or drinks, or do you often cough while eating?",
     "क्या आपको खाना या पानी निगलने में कठिनाई होती है, या खाते समय अक्सर खाँसी आती है?"),
    ("Walking_Balance", "Walking & Balance",
     "Do you have difficulty walking, such as moving slowly, feeling unsteady, or having falls?",
     "क्या आपको चलने में कठिनाई होती है, जैसे धीरे चलना, अस्थिर महसूस करना या गिर जाना?"),
    ("Breath_While_Talking", "Breath While Talking",
     "Do you run out of breath when speaking for some time?",
     "क्या कुछ देर बोलने पर आपकी साँस फूल जाती है?"),
    ("Voice_Quality", "Voice Quality",
     "Has your voice become weaker, strained, or changed compared to before?",
     "क्या आपकी आवाज़ पहले की तुलना में कमज़ोर, खिंची हुई या बदली हुई लगती है?"),
    ("Effort_in_Speaking", "Effort in Speaking",
     "Do you feel you need to strain or put extra effort to speak?",
     "क्या आपको बोलने के लिए ज़ोर लगाना या अतिरिक्त मेहनत करनी पड़ती है?"),
    ("Communication_Impact", "Communication Impact",
     "Have changes in your voice affected your confidence or how you talk with others?",
     "क्या आवाज़ में बदलाव से आपके आत्मविश्वास या दूसरों से बात करने के तरीके पर असर पड़ा है?"),
]
SUBSCALES = {"non_motor": config.QUESTION_ITEMS[0:3],
             "motor_autonomic": config.QUESTION_ITEMS[3:6],
             "voice": config.QUESTION_ITEMS[6:10]}


def score(answers: dict) -> dict:
    vals = {}
    for k in config.QUESTION_ITEMS:
        v = int(answers[k])
        if not 0 <= v <= 4:
            raise ValueError(f"{k} must be 0–4, got {v}")
        vals[k] = v
    total = sum(vals.values())
    subs = {name: {"score": sum(vals[i] for i in items), "max": 4 * len(items)}
            for name, items in SUBSCALES.items()}
    return {"items": vals, "total": total, "max": 40, "Q": total / 40.0, "subscores": subs}


def evaluate(df: pd.DataFrame, threshold: float = 0.25) -> dict:
    q = df[config.QUESTION_ITEMS].sum(axis=1).to_numpy() / 40.0
    y = df.y.to_numpy()
    yhat = (q >= threshold).astype(int)
    return {"auc": float(roc_auc_score(y, q)),
            "balanced_accuracy": float(balanced_accuracy_score(y, yhat)),
            "sensitivity": float(yhat[y == 1].mean()), "specificity": float(1 - yhat[y == 0].mean()),
            "threshold": threshold, "Q": dict(zip(df.speaker_id, q))}
