"""Generate a reproducible, fictional email dataset for development and testing."""

import argparse
import random
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = PROJECT_ROOT / "data" / "raw" / "sample_emails.csv"
DEFAULT_SEED = 42
DEFAULT_COUNT = 600

CATEGORY_DEPARTMENTS = {
    "General Inquiry": "Administration",
    "Technical Support": "IT Support",
    "Billing and Payments": "Finance",
    "Sales and Marketing": "Sales",
    "Human Resources": "Human Resources",
    "Customer Complaints": "Customer Relations",
    "Meeting and Scheduling": "Administration",
    "Project and Business Operations": "Operations",
}
CATEGORIES = tuple(CATEGORY_DEPARTMENTS)
PRIORITIES = ("Critical", "High", "Medium", "Low")

DEPARTMENT_RECIPIENTS = {
    "Administration": ("administration@example.com", "Administration team"),
    "IT Support": ("support@example.com", "IT Support team"),
    "Finance": ("finance@example.com", "Finance team"),
    "Sales": ("sales@example.com", "Sales team"),
    "Human Resources": ("people@example.com", "People team"),
    "Customer Relations": ("relations@example.com", "Customer Relations team"),
    "Operations": ("operations@example.com", "Operations team"),
}

FIRST_NAMES = (
    "Avery", "Blair", "Casey", "Devon", "Ellis", "Finley", "Greer", "Harper",
    "Indigo", "Jordan", "Kai", "Lane", "Morgan", "Noel", "Oakley", "Parker",
    "Quinn", "Reese", "Sage", "Taylor", "Uma", "Vale", "Wren", "Yael",
)
LAST_NAMES = (
    "Arden", "Briar", "Calder", "Dale", "Ember", "Farrow", "Grove", "Hale",
    "Ives", "Jules", "Keene", "Linden", "Marlow", "North", "Orin", "Pryce",
    "Quill", "Rivers", "Shaw", "Thorne", "Umber", "Vale", "West", "York",
)
FICTIONAL_COMPANIES = (
    "Cedar Vale Cooperative",
    "Harborlight Systems",
    "Juniper Ridge Supply",
    "Maple Arc Studio",
    "Northwind Field Group",
    "Orchid Bay Services",
    "Silver Fern Logistics",
    "Willow Reach Labs",
    "Brightstone Workshop",
    "Pine Harbor Collective",
    "Blue Lantern Works",
    "Redwood Signal House",
    "Mosaic Creek Partners",
    "Copper Finch Retail",
    "Lumen Bridge Services",
    "Cloudberry Office Co.",
)


@dataclass(frozen=True)
class Scenario:
    """A category-specific situation with a content-driven priority."""

    subject: str
    priority: str
    issue: str
    action: str


SCENARIOS = {
    "General Inquiry": (
        Scenario(
            "Visitor access hours for the west office",
            "Low",
            "A supplier is arriving next Thursday, and the public guide lists two different opening times for the west office.",
            "share the current visitor hours when convenient",
        ),
        Scenario(
            "Shared mailbox access for the orientation team",
            "Medium",
            "The new orientation coordinators cannot see the shared mailbox that holds the welcome schedule.",
            "confirm who can approve access before the next orientation",
        ),
        Scenario(
            "Facilities contact for the evening reception",
            "Low",
            "Our evening reception team needs the right facilities contact for a routine room setup question.",
            "point me to the current facilities contact",
        ),
        Scenario(
            "Supplier registration documents",
            "Medium",
            "A new supplier has completed the intake form but is unsure which supporting document belongs in the final section.",
            "confirm the required document list so registration can be completed",
        ),
        Scenario(
            "Current archive retention guide",
            "Low",
            "I am preparing the quarterly archive and want to use the current retention guide rather than last year's copy.",
            "send the latest guide when you have a moment",
        ),
        Scenario(
            "Accessible entrance information for a visitor",
            "Medium",
            "A visitor asked which entrance has step-free access, but the building note does not identify the after-hours route.",
            "confirm the accessible entrance and after-hours instructions",
        ),
        Scenario(
            "Room display instructions for a training session",
            "Low",
            "The training host needs the short instructions for connecting a guest laptop to the room display.",
            "share the room display instructions",
        ),
        Scenario(
            "Auditor visit schedule confirmation",
            "High",
            "An external audit visit begins at 08:00 tomorrow, and the host team still lacks the approved arrival and check-in instructions.",
            "confirm the approved check-in plan before the end of today",
        ),
    ),
    "Technical Support": (
        Scenario(
            "Customer portal sign-in outage",
            "Critical",
            "Customers in several regions receive a blank page after sign-in, leaving the service portal unavailable.",
            "start the incident bridge now and post an update within fifteen minutes",
        ),
        Scenario(
            "Production invoice export queue outage",
            "Critical",
            "The production export queue has stopped processing, and today's customer invoices are not reaching the delivery service.",
            "page the on-call engineer immediately and restore the export path",
        ),
        Scenario(
            "Single sign-on failure for the support desk",
            "Critical",
            "The support desk cannot authenticate to its case console, so incoming customer cases have no active triage view.",
            "activate the continuity procedure and confirm a working sign-in path now",
        ),
        Scenario(
            "API timeout during order lookup",
            "High",
            "Order lookup requests are timing out for multiple users, and the service team has begun manual checks.",
            "review the API latency before the next customer update",
        ),
        Scenario(
            "Mobile calendar sync delay",
            "High",
            "Meeting changes are not reaching the mobile calendar until several hours later, creating a risk of missed appointments today.",
            "confirm the sync recovery plan before the afternoon schedule",
        ),
        Scenario(
            "Desktop client update blocks file preview",
            "Medium",
            "After the latest desktop client update, several staff members can download documents but cannot preview them.",
            "check the client logs and advise on a workaround this week",
        ),
        Scenario(
            "New laptop notification settings",
            "Low",
            "A recently issued laptop is not showing optional calendar reminders, although messages and the calendar itself load normally.",
            "send the standard notification setup steps",
        ),
        Scenario(
            "Shared drive permissions after team move",
            "Medium",
            "The project group moved to a new team folder, and two read-only contributors lost access to the reference materials.",
            "compare the folder permissions with the approved team list",
        ),
    ),
    "Billing and Payments": (
        Scenario(
            "Payment settlement outage ahead of the bank cutoff",
            "Critical",
            "The settlement service is rejecting the entire morning payment batch ahead of the scheduled bank cutoff.",
            "contact the payment provider now and confirm the recovery route",
        ),
        Scenario(
            "Renewal invoice blocked by a tax discrepancy",
            "High",
            "A renewal invoice is on hold because the tax amount differs from the signed quote, and the renewal window closes today.",
            "verify the calculation and issue a corrected invoice before close of business",
        ),
        Scenario(
            "Repeated payment attempt on an open invoice",
            "High",
            "The account shows a second payment attempt while the first is still pending, and the customer needs confirmation before retrying.",
            "reconcile both payment references before the next retry",
        ),
        Scenario(
            "Failed installment before the due date",
            "High",
            "The latest installment failed and the reminder says the balance is due tomorrow, leaving little time to avoid a late account hold.",
            "confirm the available payment method and contact the account owner today",
        ),
        Scenario(
            "Refund timeline for a returned order",
            "Medium",
            "The return is marked received, but the customer-facing ledger still shows the original charge.",
            "check the refund batch and provide the expected posting date",
        ),
        Scenario(
            "Seat count on the monthly subscription",
            "Medium",
            "The monthly statement includes more seats than the active team list, and the difference has carried over from last month.",
            "compare the billed seat count with the current subscription roster",
        ),
        Scenario(
            "Receipt copy for a completed purchase",
            "Low",
            "A department coordinator needs a second copy of last month's receipt for a routine expense record.",
            "send the receipt copy when convenient",
        ),
        Scenario(
            "Archived invoice for a closed account",
            "Low",
            "The account is closed, and the former project lead is requesting an archived invoice for their records.",
            "locate the archived invoice and share the approved copy",
        ),
    ),
    "Sales and Marketing": (
        Scenario(
            "Proposal approval before today's client review",
            "High",
            "The client review is at 15:00, but the final proposal still needs a pricing approval before it can be shared.",
            "confirm the approved pricing before the client review",
        ),
        Scenario(
            "Renewal options for the Cedar Vale account",
            "High",
            "The renewal decision is due tomorrow, and the account team is waiting on the revised service options requested by the customer.",
            "send the approved renewal options to the account team today",
        ),
        Scenario(
            "Product demonstration for a regional prospect",
            "Medium",
            "A regional prospect asked for a demonstration focused on reporting and team permissions rather than a general product tour.",
            "suggest a suitable presenter and two demonstration times",
        ),
        Scenario(
            "Updated feature sheet for the autumn campaign",
            "Medium",
            "The campaign draft still uses the previous feature sheet, which omits the recently released collaboration tools.",
            "provide the current feature sheet for the campaign review",
        ),
        Scenario(
            "Follow-up material after the partner briefing",
            "Medium",
            "A partner requested a concise summary of the integration options covered during yesterday's briefing.",
            "share the approved integration summary",
        ),
        Scenario(
            "Standard pricing guide for a new inquiry",
            "Low",
            "A prospective customer is gathering general information and has not requested a quote or a meeting.",
            "send the public pricing guide when convenient",
        ),
        Scenario(
            "Marketing event banner dimensions",
            "Low",
            "The event coordinator is preparing a draft banner and needs the current dimensions for the partner display area.",
            "confirm the standard banner dimensions",
        ),
        Scenario(
            "Permission to reuse a customer quote",
            "Medium",
            "The campaign team would like to reuse a customer quote, but the approval record does not specify the channels covered.",
            "check the release terms before the campaign is published",
        ),
    ),
    "Human Resources": (
        Scenario(
            "Payroll approval queue outage before the processing cutoff",
            "Critical",
            "The payroll approval queue is unavailable before the processing cutoff, putting the scheduled pay run at risk for the whole group.",
            "activate the payroll continuity plan and confirm an owner immediately",
        ),
        Scenario(
            "Benefits enrollment deadline approaching",
            "High",
            "The enrollment window closes tomorrow, and several staff members cannot see the updated plan comparison in the benefits portal.",
            "restore the comparison page or send the approved alternative today",
        ),
        Scenario(
            "Missing training record in the team compliance report",
            "High",
            "A required training session is complete, but the team compliance report still shows the entire cohort as overdue.",
            "reconcile the attendance record before the reporting deadline",
        ),
        Scenario(
            "New starter schedule for the design group",
            "Medium",
            "The hiring manager has confirmed the start date but has not received the first-week orientation schedule.",
            "share the current onboarding schedule with the manager",
        ),
        Scenario(
            "Remote work guidance for a temporary move",
            "Medium",
            "A staff member will work from another office for two weeks and needs the current approval steps.",
            "confirm which temporary-location form should be used",
        ),
        Scenario(
            "Internal role description for the operations team",
            "Medium",
            "The internal role description still lists a reporting line that changed during the last team restructure.",
            "check the reporting details with the hiring manager",
        ),
        Scenario(
            "Office move checklist for a small team",
            "Low",
            "A five-person team is moving desks next month and is looking for the standard checklist.",
            "send the current office move checklist",
        ),
        Scenario(
            "Optional learning session calendar",
            "Low",
            "Several colleagues asked where to find the schedule for optional learning sessions later this quarter.",
            "point the group to the learning calendar",
        ),
    ),
    "Customer Complaints": (
        Scenario(
            "Hosted workspace outage affecting multiple customers",
            "Critical",
            "Several customers report that their hosted workspaces are unavailable, and the issue is affecting active business operations.",
            "open the major-incident response and send the first customer update now",
        ),
        Scenario(
            "Replacement shipment missed the promised date",
            "High",
            "A replacement shipment missed its confirmed delivery date, and the customer needs a dependable update before a site visit tomorrow.",
            "confirm the shipment location and provide a recovery date today",
        ),
        Scenario(
            "Service credit request after repeated delays",
            "High",
            "The customer has documented three missed service appointments and is waiting for a decision on the requested service credit.",
            "review the case history and assign a decision owner today",
        ),
        Scenario(
            "Unresolved case transferred between teams",
            "Medium",
            "The same case has been transferred twice without a clear owner, and the customer has had to repeat the timeline.",
            "assign one case owner and summarize the next step",
        ),
        Scenario(
            "Incorrect item in a completed delivery",
            "Medium",
            "The delivered package arrived on time, but one item does not match the order confirmation.",
            "compare the packing record with the order and offer the available remedy",
        ),
        Scenario(
            "Response tone in a support conversation",
            "Medium",
            "A customer felt the last reply dismissed a reasonable question and has asked for a clearer explanation.",
            "review the conversation and prepare a respectful follow-up",
        ),
        Scenario(
            "Minor packaging damage reported after delivery",
            "Low",
            "The outer packaging has a small scuff, while the customer confirms the contents are intact and usable.",
            "record the note and explain the standard reporting process",
        ),
        Scenario(
            "Request for a copy of a closed complaint",
            "Low",
            "The issue was resolved last month, and the customer would like a copy of the final case summary.",
            "send the approved case summary when convenient",
        ),
    ),
    "Meeting and Scheduling": (
        Scenario(
            "Reschedule the quarterly planning review",
            "Medium",
            "Two required reviewers have a conflict with the quarterly planning review currently set for Thursday afternoon.",
            "find a replacement time that includes both reviewers",
        ),
        Scenario(
            "Time-zone check for the partner workshop",
            "Medium",
            "The partner workshop includes attendees in three time zones, and the invitation lists the start time without a zone.",
            "confirm the time zone and update the calendar invitation",
        ),
        Scenario(
            "Conference room for the Monday project sync",
            "Low",
            "The Monday project sync moved from a video call to an in-person session, so the organizer needs a room for eight people.",
            "suggest an available room for the new format",
        ),
        Scenario(
            "Agenda for the monthly operations meeting",
            "Low",
            "The organizer is collecting agenda items for next month's routine operations meeting.",
            "add the open handoff item to the agenda",
        ),
        Scenario(
            "Optional check-in with the new coordinator",
            "Low",
            "A new coordinator would like a short introduction to the teams they will work with during the quarter.",
            "share a few open times for an introductory check-in",
        ),
        Scenario(
            "Room change for the training session",
            "Medium",
            "The training group has outgrown the original room, and the updated location has not reached the remote attendees.",
            "confirm a larger room and send the revised invitation",
        ),
        Scenario(
            "Executive review moved ahead by one day",
            "High",
            "The executive review was moved to tomorrow, but the final presenters still have the old date in their calendar.",
            "send the corrected invitation and confirm presenter availability today",
        ),
        Scenario(
            "Visitor check-in for a routine project meeting",
            "Low",
            "A guest is joining a routine project meeting and needs the building check-in details.",
            "share the visitor instructions with the meeting host",
        ),
    ),
    "Project and Business Operations": (
        Scenario(
            "Release rollback required after a failed deployment",
            "Critical",
            "The latest deployment has corrupted the customer-facing status view, and the prepared rollback has not been started.",
            "pause the rollout and begin the approved rollback immediately",
        ),
        Scenario(
            "Dispatch queue outage at the regional hub",
            "Critical",
            "The regional dispatch queue has stopped updating, leaving today's outbound orders without confirmed routing.",
            "activate the dispatch continuity plan and assign an incident lead now",
        ),
        Scenario(
            "Migration sign-off before the supplier cutoff",
            "High",
            "The data migration is ready for review, but the supplier's validation window closes at the end of today.",
            "complete the outstanding sign-off before the supplier cutoff",
        ),
        Scenario(
            "Operations handoff for the new service schedule",
            "High",
            "The new service schedule starts tomorrow, and the receiving team has not confirmed ownership of the final handoff.",
            "name the receiving owner and confirm the handoff today",
        ),
        Scenario(
            "Dependency review for the next project milestone",
            "Medium",
            "Two work items depend on the same review, but the project tracker still lists different target dates.",
            "align the target dates with both workstream owners",
        ),
        Scenario(
            "Updated procedure for weekly stock reconciliation",
            "Medium",
            "The weekly reconciliation procedure changed, while the shared operations folder still contains the previous version.",
            "replace the outdated procedure and notify the team",
        ),
        Scenario(
            "Process map for a completed facilities change",
            "Low",
            "A completed facilities change needs a simple process-map update before the next routine review.",
            "add the completed change to the process map",
        ),
        Scenario(
            "Monthly metrics deck for the planning archive",
            "Low",
            "The monthly metrics review is complete, and the archive copy is missing the final slide deck.",
            "place the approved deck in the planning archive",
        ),
    ),
}

CONTEXT_DETAILS = {
    "General Inquiry": (
        "The internal directory and the staff reference page list different extensions.",
        "I checked the shared information page, but it does not cover this particular case.",
        "The request concerns a one-time arrangement rather than a permanent policy change.",
        "The published guidance is clear for staff but does not explain the visitor process.",
        "The last orientation raised the same question, so a current answer would help the next group.",
        "I would rather confirm the approved instructions than forward an older note.",
        "The relevant team is available this week if a quick clarification is needed.",
        "No change has been made yet; I am checking before sharing instructions.",
    ),
    "Technical Support": (
        "The behavior persisted after a fresh sign-in and a restart of the affected client.",
        "A second staff member reproduced the same result on a separate workstation.",
        "The issue began after the scheduled update, although not every account is affected.",
        "The team has kept a copy of the relevant log times for the investigation.",
        "A temporary workaround is available, but it requires a manual step for each request.",
        "The service dashboard and the user report show the same time window.",
        "No configuration change has been made while the impact is being assessed.",
        "The support desk can provide a test account if that would help reproduce the issue.",
    ),
    "Billing and Payments": (
        "The account ledger and the customer-facing statement do not currently agree.",
        "I compared the reference with the previous statement, and the difference remains.",
        "The customer has not submitted another payment while we check the pending entry.",
        "The finance queue contains the original document but not a corrected copy.",
        "The account is still active, and no service change has been requested.",
        "The amount is recorded in the monthly ledger, but its status is not clear.",
        "The customer is waiting for a written explanation before taking another step.",
        "I have kept the original reference so the adjustment can be traced cleanly.",
    ),
    "Sales and Marketing": (
        "The prospect asked for a written answer they can share with their review group.",
        "The current draft still uses a feature description from the previous release.",
        "The account team has not promised a discount or a delivery date.",
        "The material should use the approved wording from the latest product guide.",
        "A short, specific response would be more useful than the general brochure.",
        "The request is for planning purposes and does not require a new contract.",
        "The campaign coordinator can update the draft as soon as the approved copy arrives.",
        "The prospect asked us to keep the next step clear and easy to schedule.",
    ),
    "Human Resources": (
        "The current internal guidance does not answer this particular situation.",
        "The manager has confirmed the team details but has not received the latest form.",
        "No personal records are included in this request; it concerns the standard process.",
        "The team would like to use the approved guidance rather than an old checklist.",
        "A clear owner will prevent the request from being sent between teams again.",
        "The staff member is waiting for process information, not a change to their record.",
        "The relevant manager is available to confirm the timing if needed.",
        "The shared resource page still points to the previous version of the instructions.",
    ),
    "Customer Complaints": (
        "The customer has already shared the timeline and does not want to repeat it.",
        "A single named owner would make the next update easier to follow.",
        "The case notes include the previous contact and the promised follow-up date.",
        "The customer asked for a practical next step rather than a generic apology.",
        "The service team can confirm the operational details before we respond.",
        "The customer is waiting for an update that matches the facts in the case history.",
        "I have left the original order details unchanged while the case is reviewed.",
        "The next response should include a clear owner and a realistic timeframe.",
    ),
    "Meeting and Scheduling": (
        "Two attendees are joining remotely, so the calendar location needs to be explicit.",
        "The organizer can adjust the agenda once the time is confirmed.",
        "The previous invitation is still on the calendars of several participants.",
        "One attendee has a fixed client commitment during the original time slot.",
        "The host has asked us not to send a replacement invitation until the room is confirmed.",
        "The participant list includes colleagues working in different time zones.",
        "The meeting can remain the same length if a new time is easier to find.",
        "A concise update should prevent participants from keeping both invitations.",
    ),
    "Project and Business Operations": (
        "The project tracker and the handoff note do not show the same owner.",
        "The receiving team has not changed the live schedule while the dependency is reviewed.",
        "The latest approved procedure is available in the shared operations folder.",
        "The current plan lists the dependency, but its completion evidence is missing.",
        "The operations lead can confirm the fallback if the planned route is unavailable.",
        "No irreversible change has been made to the production schedule.",
        "The next review is already on the calendar, but the decision is needed sooner.",
        "The team needs one current version of the handoff rather than another copy.",
    ),
}

SUBJECT_PREFIXES = (
    "",
    "Information: ",
    "Update: ",
    "Follow-up: ",
    "Review: ",
    "Next steps: ",
    "Status: ",
    "Team note: ",
    "Open item: ",
    "For review: ",
    "Planning: ",
    "Coordination: ",
    "Reference: ",
)

BODY_STYLES = (
    "Hi {recipient_group},\n\n{issue}\n\n{detail} {request}\n\nThanks,\n{sender_name}",
    "Hello {recipient_group},\n\nI'm following up on a request. {issue} {detail}\n\n{request}\n\nRegards,\n{sender_name}",
    "Good morning {recipient_group},\n\n{detail}\n\n{issue}\n\nCould you please {action}?\n\nBest,\n{sender_name}",
    "Team,\n\nI'm flagging this for review. {issue}\n\n{detail} {request}\n\nAppreciate your help,\n{sender_name}",
    "{issue}\n\n{detail}\n\n{request}\n\nThank you,\n{sender_name}",
    "A note for the record:\n\n{issue}\n\n{detail} {request}\n\n{sender_name}",
    "Hi there,\n\n{detail} {issue}\n\nFor follow-up, please {action}.\n\nBest,\n{sender_name}",
    "Good afternoon,\n\n{issue}\n\n{detail}\n\n{request}\n\nKind regards,\n{sender_name}",
)


def generate_dataset(count: int = DEFAULT_COUNT, seed: int = DEFAULT_SEED) -> pd.DataFrame:
    """Return a balanced, reproducible dataset with content-based priority labels."""
    if count < 500:
        raise ValueError("Dataset size must be at least 500 emails.")
    if seed < 0:
        raise ValueError("Random seed must be a non-negative integer.")

    rng = random.Random(seed)
    base_count, remainder = divmod(count, len(CATEGORIES))
    category_counts = {
        category: base_count + (index < remainder)
        for index, category in enumerate(CATEGORIES)
    }
    contacts = [
        (first, last)
        for first in FIRST_NAMES
        for last in LAST_NAMES
    ]
    rows: list[dict[str, object]] = []
    start_date = datetime(2025, 1, 1, tzinfo=timezone.utc)

    for category in CATEGORIES:
        department = CATEGORY_DEPARTMENTS[category]
        recipient, recipient_group = DEPARTMENT_RECIPIENTS[department]
        scenarios = SCENARIOS[category]
        used_subject_prefixes: dict[int, set[int]] = {
            index: set() for index in range(len(scenarios))
        }
        used_body_combinations: dict[int, set[tuple[int, int]]] = {
            index: set() for index in range(len(scenarios))
        }

        for category_index in range(category_counts[category]):
            scenario_index = category_index % len(scenarios)
            scenario = scenarios[scenario_index]
            first_name, last_name = rng.choice(contacts)
            company = rng.choice(FICTIONAL_COMPANIES)
            sender_name = f"{first_name} {last_name}\n{company}"
            company_domain = "".join(
                character.lower() for character in company if character.isalnum()
            )
            sender = (
                f"{first_name.lower()}.{last_name.lower()}@"
                f"{company_domain}.example.com"
            )
            topic = scenario.subject.format(company=company)
            issue = scenario.issue.format(company=company)
            action = scenario.action.format(company=company)

            available_prefixes = [
                index
                for index in range(len(SUBJECT_PREFIXES))
                if index not in used_subject_prefixes[scenario_index]
            ]
            prefix_index = rng.choice(available_prefixes)
            used_subject_prefixes[scenario_index].add(prefix_index)
            subject = f"{SUBJECT_PREFIXES[prefix_index]}{topic}".strip()

            available_body_combinations = [
                (style_index, detail_index)
                for style_index in range(len(BODY_STYLES))
                for detail_index in range(len(CONTEXT_DETAILS[category]))
                if (style_index, detail_index)
                not in used_body_combinations[scenario_index]
            ]
            style_index, detail_index = rng.choice(available_body_combinations)
            used_body_combinations[scenario_index].add((style_index, detail_index))

            detail = CONTEXT_DETAILS[category][detail_index].format(company=company)
            if scenario.priority == "Critical":
                request = f"Please {action}."
            elif scenario.priority == "High":
                request = f"Please {action}."
            elif scenario.priority == "Medium":
                request = f"Could you {action}?"
            else:
                request = f"Please {action}."

            body = BODY_STYLES[style_index].format(
                recipient_group=recipient_group,
                issue=issue,
                detail=detail,
                request=request,
                sender_name=sender_name,
                action=action,
            )

            received_at = start_date + timedelta(
                seconds=rng.randrange(365 * 24 * 60 * 60)
            )
            rows.append(
                {
                    "sender": sender,
                    "recipient": recipient,
                    "subject": subject,
                    "body": body,
                    "received_at": received_at.isoformat(timespec="seconds"),
                    "source": "CSV",
                    "category": category,
                    "priority": scenario.priority,
                    "department": department,
                }
            )

    rng.shuffle(rows)
    for email_id, row in enumerate(rows, start=1):
        row["id"] = email_id
        row["external_email_id"] = f"sample-{email_id:06d}"

    columns = [
        "id",
        "external_email_id",
        "sender",
        "recipient",
        "subject",
        "body",
        "received_at",
        "source",
        "category",
        "priority",
        "department",
    ]
    return pd.DataFrame(rows, columns=columns)


def write_dataset(
    output_path: Path = DEFAULT_OUTPUT,
    count: int = DEFAULT_COUNT,
    seed: int = DEFAULT_SEED,
) -> pd.DataFrame:
    """Generate and write the raw CSV, creating its parent directory if needed."""
    dataset = generate_dataset(count=count, seed=seed)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    dataset.to_csv(output_path, index=False, encoding="utf-8")
    return dataset


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--count", type=int, default=DEFAULT_COUNT)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    dataset = write_dataset(args.output, count=args.count, seed=args.seed)
    print(f"Generated {len(dataset)} emails: {args.output}")
    print(dataset["category"].value_counts().reindex(CATEGORIES, fill_value=0).to_string())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
