"""Explainable Multi-Modal Decision Engine for the Smart Doorbell."""
from hub.config import BATTERY_CRITICAL_DAYS, BATTERY_LOW_DAYS
from hub.schemas import AudioResult, BatteryResult, DecisionOutput, GestureResult


class DecisionEngine:
    """Combines Battery, Audio, and Gesture predictions into an explainable doorbell action."""

    @staticmethod
    def decide(
        battery: BatteryResult,
        audio: AudioResult,
        gesture: GestureResult,
    ) -> DecisionOutput:
        if battery.status != "success" or audio.status != "success" or gesture.status != "success":
            failed = [
                name
                for name, res in (("battery", battery), ("audio", audio), ("gesture", gesture))
                if res.status != "success"
            ]
            return DecisionOutput(
                action="SYSTEM_DEGRADED",
                priority="critical",
                battery_advisory="UNKNOWN",
                reason=f"One or more inference modules failed: {', '.join(failed)}.",
                rule_id="RULE_00_MODULE_FAILURE",
            )

        days_left = float(battery.prediction["days_left"])
        audio_cmd = str(audio.prediction["predicted_class"])
        gesture_cls = str(gesture.prediction["predicted_class"])

        if days_left < BATTERY_CRITICAL_DAYS:
            battery_advisory = f"CRITICAL ({days_left:.1f} days left)"
        elif days_left < BATTERY_LOW_DAYS:
            battery_advisory = f"LOW ({days_left:.1f} days left)"
        else:
            battery_advisory = f"GOOD ({days_left:.1f} days left)"

        # Rule 1: Explicit Do-Not-Disturb / Stop (Audio 'stop'/'off' or Gesture 'tilt')
        if audio_cmd in ("stop", "off") or gesture_cls == "tilt":
            return DecisionOutput(
                action="DO_NOT_DISTURB",
                priority="silent",
                battery_advisory=battery_advisory,
                reason=f"Silent/DND triggered by audio='{audio_cmd}' and gesture='{gesture_cls}'.",
                rule_id="RULE_01_DO_NOT_DISTURB",
            )

        # Rule 2: Critical Battery Override (suppress normal chime, alert owner)
        if days_left < BATTERY_CRITICAL_DAYS:
            return DecisionOutput(
                action="LOW_BATTERY_ALERT",
                priority="critical",
                battery_advisory=battery_advisory,
                reason=(
                    f"Battery critically low ({days_left:.1f} days < {BATTERY_CRITICAL_DAYS} days); "
                    f"eco-mode active while input was audio='{audio_cmd}', gesture='{gesture_cls}'."
                ),
                rule_id="RULE_02_CRITICAL_BATTERY",
            )

        # Rule 3: Urgent Shake Gesture
        if gesture_cls == "shake":
            return DecisionOutput(
                action="URGENT_ALERT",
                priority="high",
                battery_advisory=battery_advisory,
                reason=f"Urgent 'shake' gesture detected (audio='{audio_cmd}').",
                rule_id="RULE_03_URGENT_SHAKE",
            )

        # Rule 4: Multi-Modal Confirmation (Voice 'on'/'go' + 'wave'/'knock')
        if audio_cmd in ("on", "go") and gesture_cls in ("wave", "knock"):
            return DecisionOutput(
                action="RING_AND_WELCOME",
                priority="high",
                battery_advisory=battery_advisory,
                reason=f"Multi-modal confirmation: audio='{audio_cmd}' + gesture='{gesture_cls}'.",
                rule_id="RULE_04_MULTIMODAL_RING",
            )

        # Rule 5: Visitor Wave or Knock
        if gesture_cls in ("wave", "knock"):
            return DecisionOutput(
                action="RING_DOORBELL",
                priority="normal",
                battery_advisory=battery_advisory,
                reason=f"Visitor '{gesture_cls}' gesture detected (audio='{audio_cmd}').",
                rule_id="RULE_05_GESTURE_RING",
            )

        # Rule 6: Circle Gesture -> Leave a Message
        if gesture_cls == "circle":
            return DecisionOutput(
                action="RECORD_MESSAGE",
                priority="normal",
                battery_advisory=battery_advisory,
                reason=f"'circle' gesture detected — prompt visitor to leave a message (audio='{audio_cmd}').",
                rule_id="RULE_06_CIRCLE_MESSAGE",
            )

        # Rule 7: Voice Command 'on'/'go' without active gesture
        if audio_cmd in ("on", "go"):
            return DecisionOutput(
                action="ACTIVATE_GREETING",
                priority="normal",
                battery_advisory=battery_advisory,
                reason=f"Voice command '{audio_cmd}' detected while gesture='{gesture_cls}'.",
                rule_id="RULE_07_VOICE_WAKE",
            )

        # Rule 8: Default Standby
        return DecisionOutput(
            action="STANDBY",
            priority="normal",
            battery_advisory=battery_advisory,
            reason=f"No active trigger (audio='{audio_cmd}', gesture='{gesture_cls}').",
            rule_id="RULE_08_STANDBY",
        )
