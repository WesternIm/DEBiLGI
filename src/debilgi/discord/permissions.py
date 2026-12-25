"""Minimal Discord gateway intents and bot permissions."""

from __future__ import annotations

import discord


def build_intents() -> discord.Intents:
    intents = discord.Intents.none()
    intents.guilds = True
    intents.messages = True
    intents.reactions = True
    intents.message_content = True
    return intents
