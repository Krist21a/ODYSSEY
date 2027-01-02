"""Fit a selected mobile seed on new start jitters. No feedback from the held-out course."""
from climb import Controller,SIGMA as RAW
from lab import params
DEFAULT=params('starts')
SIGMA=RAW.copy()
