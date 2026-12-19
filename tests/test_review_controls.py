from unittest.mock import Mock, patch

import pytest
from langchain_core.messages import HumanMessage
from pydantic import ValidationError

import review


def intent(items, reference="Raju", requested=True, pending=False):
    return review.EntryIntent(
        entry_requested=requested,
        customer_reference=reference,
        use_pending_customer=pending,
        items=items,
        clarification="Please clarify the entry.",
    )


def test_swapped_entries_and_correction():
    with patch("review.customer_resolved", return_value=True):
        items = [dict(type="GIVEN", amount=50), dict(type="RECEIVED", amount=100)]
        args = dict(customer_id="a", items=items)
        assert not review.unresolved(args, intent(items))
        swapped = [dict(type="RECEIVED", amount=50), dict(type="GIVEN", amount=100)]
        assert "direction" in review.unresolved(args, intent(swapped))
        prior = {"preview": {"customer_id": "a", "type": "GIVEN"}}
        corrected = intent([dict(type="GIVEN", amount=1500)], reference=None, pending=True)
        assert "amount" in review.unresolved(dict(customer_id="a", items=items[:1]), corrected, prior)


def test_negated_or_unrecognized_amounts_are_rejected():
    proposed = {"customer_id": "a", "items": [dict(type="GIVEN", amount=250)]}
    with patch("review.customer_resolved", return_value=True):
        assert not review.unresolved(proposed, intent(proposed["items"]))
        assert "amount" in review.unresolved(proposed, intent(proposed["items"], requested=False))
        assert "amount" in review.unresolved(proposed, intent([dict(type="GIVEN", amount=-250)]))
        assert "direction" in review.unresolved(proposed, intent([dict(type="UNKNOWN", amount=250)]))
    with patch("review.customer_resolved", return_value=False):
        assert "customer" in review.unresolved(proposed, intent(proposed["items"]))


def test_structured_reviewer_receives_dialogue_and_previous_preview():
    model = Mock()
    structured = model.with_structured_output.return_value
    extracted = intent([dict(type="GIVEN", amount=250)])
    structured.invoke.return_value = extracted
    dialogue = [{"role": "human", "content": "Raju gets two hundred and fifty on credit"}]
    draft = {"preview": {"customer_name": "Raju", "amount": 200}, "action_id": "private-id"}
    assert review.interpret(model, dialogue, draft, "auto", "stage_transaction") is extracted
    model.with_structured_output.assert_called_once_with(review.EntryIntent)
    request = structured.invoke.call_args.args[0][-1]
    assert isinstance(request, HumanMessage)
    assert "two hundred and fifty" in request.content and "200" in request.content
    assert "private-id" not in request.content


def test_regional_readback_and_note_change():
    wording = review.ReviewWording(
        credit="उधार", repayment="जमा", note="नोट", language="hi-IN",
        pending_template="{customer} का बदलाव: {entries}। बकाया {before} से {after}। अभी सेव नहीं हुआ। सेव करूँ?",
        saved_template="सेव हुआ। {customer} का बकाया {balance}।",
    )
    action = {
        "tool_name": "update_transaction",
        "preview": {
            "customer_name": "Raju", "amount": 500, "type": "GIVEN",
            "current_balance": 100, "new_balance": 600, "old_note": "Tea", "note": "Groceries",
            "summary": "Update entry: Raju, ₹500 credit (note: Tea → Groceries)",
        },
    }
    reply = review.readback(action, wording)
    assert "उधार" in reply and "₹500" in reply and "₹600" in reply
    assert "Tea" in reply and "Groceries" in reply
    assert "₹500" in review.readback(action)
    with pytest.raises(ValidationError):
        review.ReviewWording.model_validate({**wording.model_dump(), "credit": "₹999"})


def test_templates_cannot_replace_or_invent_amounts():
    facts = {"customer": "Raju", "balance": "₹500"}
    assert review.fill_template("Saved {customer}. Balance {balance}.", **facts) == "Saved Raju. Balance ₹500."
    assert review.fill_template("Saved {customer}. Balance ₹999.", **facts) is None
    assert review.fill_template("Saved {customer}. {balance} {balance}", **facts) is None
    assert review.fill_template("Saved {customer}. {balance} {invented}", **facts) is None


def test_voice_language_uses_model_and_respects_explicit_selection(monkeypatch):
    import voice
    import workflow

    model = Mock()
    monkeypatch.setattr(workflow, "llm", model)
    model.with_structured_output.return_value.invoke.return_value = review.SpeechLocale(language="mr-IN")
    assert voice.reply_language("auto", "पैसे मिळाले") == "mr-IN"
    assert voice.reply_language("auto", "Baki jama ho gaya", "hi-IN") == "hi-IN"
    assert voice.reply_language("en-IN", "पैसे मिळाले") == "en-IN"
    model.with_structured_output.assert_called_once_with(review.SpeechLocale)
