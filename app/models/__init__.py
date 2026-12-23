"""SQLAlchemy models for users, emails, analysis, and feedback."""

from datetime import datetime, timezone

from flask_login import UserMixin
from werkzeug.security import check_password_hash, generate_password_hash

from ..extensions import db


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


conversation_emails = db.Table(
    "conversation_emails",
    db.Column(
        "conversation_id",
        db.Integer,
        db.ForeignKey("conversations.id", ondelete="CASCADE"),
        primary_key=True,
    ),
    db.Column(
        "email_id",
        db.Integer,
        db.ForeignKey("emails.id", ondelete="CASCADE"),
        nullable=False,
        primary_key=True,
        unique=True,
        index=True,
    ),
)


class User(UserMixin, db.Model):
    """An account that can submit corrections and be assigned workflows."""

    __tablename__ = "users"

    id = db.Column(db.Integer, primary_key=True)
    full_name = db.Column(db.String(120), nullable=True)
    username = db.Column(db.String(80), nullable=False, unique=True)
    email = db.Column(db.String(255), nullable=False, unique=True)
    password_hash = db.Column(db.String(255), nullable=False)
    created_at = db.Column(db.DateTime(timezone=True), nullable=False, default=_utcnow)
    updated_at = db.Column(
        db.DateTime(timezone=True), nullable=False, default=_utcnow, onupdate=_utcnow
    )
    is_active = db.Column(db.Boolean, nullable=False, default=True)
    is_admin = db.Column(db.Boolean, nullable=False, default=False, index=True)

    corrections = db.relationship(
        "EmailCorrection",
        back_populates="corrector",
        foreign_keys="EmailCorrection.corrected_by",
    )
    assigned_workflows = db.relationship(
        "Workflow",
        back_populates="assignee",
        foreign_keys="Workflow.assigned_to",
    )
    workflow_changes = db.relationship(
        "WorkflowChange",
        back_populates="changed_by_user",
        foreign_keys="WorkflowChange.changed_by",
    )
    gmail_connection = db.relationship(
        "GmailConnection",
        back_populates="user",
        cascade="all, delete-orphan",
        uselist=False,
    )

    def set_password(self, password: str) -> None:
        """Hash and store a password; plaintext is never persisted."""
        if not password:
            raise ValueError("Password must not be empty.")
        self.password_hash = generate_password_hash(password)

    def check_password(self, password: str) -> bool:
        """Check a plaintext candidate against the stored password hash."""
        return check_password_hash(self.password_hash, password)

    def __repr__(self) -> str:
        return f"<User id={self.id!r} username={self.username!r}>"


class GmailConnection(db.Model):
    """One user's encrypted, read-only Gmail OAuth connection."""

    __tablename__ = "gmail_connections"

    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(
        db.Integer,
        db.ForeignKey("users.id", ondelete="CASCADE"),
        nullable=False,
        unique=True,
        index=True,
    )
    email_address = db.Column(db.String(320), nullable=True)
    encrypted_credentials = db.Column(db.Text, nullable=True)
    scopes = db.Column(db.Text, nullable=False, default="[]")
    last_sync_at = db.Column(db.DateTime(timezone=True), nullable=True)
    created_at = db.Column(db.DateTime(timezone=True), nullable=False, default=_utcnow)
    updated_at = db.Column(
        db.DateTime(timezone=True), nullable=False, default=_utcnow, onupdate=_utcnow
    )

    user = db.relationship("User", back_populates="gmail_connection")
    emails = db.relationship("Email", back_populates="gmail_connection")
    sync_runs = db.relationship(
        "GmailSyncRun",
        back_populates="connection",
        cascade="all, delete-orphan",
        order_by="GmailSyncRun.started_at.desc(), GmailSyncRun.id.desc()",
    )

    @property
    def is_connected(self) -> bool:
        """Credentials are stored only as authenticated ciphertext."""
        return bool(self.encrypted_credentials)

    def __repr__(self) -> str:
        return f"<GmailConnection id={self.id!r} user_id={self.user_id!r}>"


class GmailSyncRun(db.Model):
    """A sanitized summary of one user-requested Gmail synchronization."""

    __tablename__ = "gmail_sync_runs"
    __table_args__ = (
        db.CheckConstraint(
            "synchronization_status IN ('Running', 'Success', 'Partial', 'Failed')",
            name="ck_gmail_sync_runs_status",
        ),
        db.Index("ix_gmail_sync_runs_connection_started", "connection_id", "started_at"),
    )

    id = db.Column(db.Integer, primary_key=True)
    connection_id = db.Column(
        db.Integer,
        db.ForeignKey("gmail_connections.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    started_at = db.Column(db.DateTime(timezone=True), nullable=False, default=_utcnow)
    finished_at = db.Column(db.DateTime(timezone=True), nullable=True)
    synchronization_status = db.Column(
        db.String(16), nullable=False, default="Running", index=True
    )
    total_fetched = db.Column(db.Integer, nullable=False, default=0)
    newly_imported = db.Column(db.Integer, nullable=False, default=0)
    already_existing = db.Column(db.Integer, nullable=False, default=0)
    failed = db.Column(db.Integer, nullable=False, default=0)
    skipped = db.Column(db.Integer, nullable=False, default=0)
    error_summary = db.Column(db.Text, nullable=True)

    connection = db.relationship("GmailConnection", back_populates="sync_runs")

    def __repr__(self) -> str:
        return (
            f"<GmailSyncRun id={self.id!r} "
            f"status={self.synchronization_status!r}>"
        )


class Email(db.Model):
    """An imported email and its downstream analysis/workflow records."""

    __tablename__ = "emails"
    __table_args__ = (
        db.CheckConstraint("source IN ('CSV', 'Gmail')", name="ck_emails_source"),
        db.Index(
            "uq_emails_message_id_not_empty",
            "message_id",
            unique=True,
            sqlite_where=db.text("message_id IS NOT NULL AND message_id != ''"),
        ),
        db.Index(
            "ix_emails_gmail_connection_received_at",
            "gmail_connection_id",
            "received_at",
        ),
        db.Index("ix_emails_gmail_thread_id", "gmail_thread_id"),
        db.CheckConstraint(
            "processing_status IN "
            "('Pending', 'Processing', 'Completed', 'Partially Completed', 'Failed')",
            name="ck_emails_processing_status",
        ),
    )

    id = db.Column(db.Integer, primary_key=True)
    external_email_id = db.Column(db.String(255), nullable=True, unique=True)
    sender = db.Column(db.String(320), nullable=False, index=True)
    recipient = db.Column(db.String(320), nullable=False)
    subject = db.Column(db.String(998), nullable=True)
    body = db.Column(db.Text, nullable=True)
    message_id = db.Column(db.String(998), nullable=True)
    in_reply_to = db.Column(db.String(998), nullable=True)
    references = db.Column(db.Text, nullable=True)
    gmail_thread_id = db.Column(db.String(255), nullable=True)
    gmail_connection_id = db.Column(
        db.Integer,
        db.ForeignKey("gmail_connections.id", ondelete="SET NULL"),
        nullable=True,
        index=True,
    )
    cc_recipients = db.Column(db.Text, nullable=True)
    attachment_metadata = db.Column(db.Text, nullable=True)
    received_at = db.Column(db.DateTime(timezone=True), nullable=False, index=True)
    source = db.Column(db.String(16), nullable=False, default="CSV")
    category = db.Column(db.String(64), nullable=True, index=True)
    priority = db.Column(db.String(32), nullable=True, index=True)
    classification_confidence = db.Column(db.Float, nullable=True)
    urgency_score = db.Column(db.Float, nullable=True)
    status = db.Column(db.String(32), nullable=False, default="New")
    processing_status = db.Column(
        db.String(32), nullable=False, default="Pending", index=True
    )
    processing_stages = db.Column(db.Text, nullable=False, default="{}")
    processing_started_at = db.Column(db.DateTime(timezone=True), nullable=True)
    processing_completed_at = db.Column(db.DateTime(timezone=True), nullable=True)
    created_at = db.Column(db.DateTime(timezone=True), nullable=False, default=_utcnow)
    updated_at = db.Column(
        db.DateTime(timezone=True), nullable=False, default=_utcnow, onupdate=_utcnow
    )

    extracted_entities = db.relationship(
        "ExtractedEntity",
        back_populates="email",
        cascade="all, delete-orphan",
        passive_deletes=True,
    )
    analyses = db.relationship(
        "EmailAnalysis",
        back_populates="email",
        cascade="all, delete-orphan",
        passive_deletes=True,
    )
    workflows = db.relationship(
        "Workflow",
        back_populates="email",
        cascade="all, delete-orphan",
        passive_deletes=True,
    )
    corrections = db.relationship(
        "EmailCorrection",
        back_populates="email",
        cascade="all, delete-orphan",
        passive_deletes=True,
    )
    conversations = db.relationship(
        "Conversation",
        secondary=conversation_emails,
        back_populates="emails",
        passive_deletes=True,
    )
    gmail_connection = db.relationship("GmailConnection", back_populates="emails")

    def __repr__(self) -> str:
        return f"<Email id={self.id!r} sender={self.sender!r}>"


class Conversation(db.Model):
    """A detected group of related emails; status is never inferred as resolved."""

    __tablename__ = "conversations"
    __table_args__ = (
        db.CheckConstraint(
            "conversation_status IN ('Open', 'Waiting for Reply', 'Resolved')",
            name="ck_conversations_status",
        ),
        db.Index("ix_conversations_last_received_at", "last_received_at"),
        db.Index("ix_conversations_normalized_subject", "normalized_subject"),
    )

    STATUS_OPEN = "Open"
    STATUS_WAITING = "Waiting for Reply"
    STATUS_RESOLVED = "Resolved"

    id = db.Column(db.Integer, primary_key=True)
    conversation_key = db.Column(db.String(64), nullable=False, unique=True)
    normalized_subject = db.Column(db.String(998), nullable=False, default="")
    conversation_status = db.Column(
        db.String(32), nullable=False, default=STATUS_OPEN, index=True
    )
    first_received_at = db.Column(db.DateTime(timezone=True), nullable=True)
    last_received_at = db.Column(db.DateTime(timezone=True), nullable=True)
    detection_method = db.Column(db.String(32), nullable=False)
    matching_evidence = db.Column(db.Text, nullable=False, default="[]")
    created_at = db.Column(db.DateTime(timezone=True), nullable=False, default=_utcnow)
    updated_at = db.Column(
        db.DateTime(timezone=True), nullable=False, default=_utcnow, onupdate=_utcnow
    )

    emails = db.relationship(
        "Email",
        secondary=conversation_emails,
        back_populates="conversations",
        passive_deletes=True,
        order_by="Email.received_at, Email.id",
    )

    @property
    def participant_addresses(self) -> list[str]:
        """Return distinct addresses found in member email sender/recipient fields."""
        from email.utils import getaddresses

        addresses: set[str] = set()
        for email_record in self.emails:
            for _, address in getaddresses(
                [email_record.sender or "", email_record.recipient or ""]
            ):
                if "@" in address:
                    addresses.add(address.strip().lower())
        return sorted(addresses)

    def __repr__(self) -> str:
        return f"<Conversation id={self.id!r} status={self.conversation_status!r}>"


class ExtractedEntity(db.Model):
    """An entity extracted from an email by a future processing phase."""

    __tablename__ = "extracted_entities"

    id = db.Column(db.Integer, primary_key=True)
    email_id = db.Column(
        db.Integer,
        db.ForeignKey("emails.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    entity_type = db.Column(db.String(64), nullable=False)
    entity_value = db.Column(db.Text, nullable=False)
    start_position = db.Column(db.Integer, nullable=True)
    end_position = db.Column(db.Integer, nullable=True)
    source_text = db.Column(db.Text, nullable=True)
    extraction_method = db.Column(db.String(32), nullable=True, index=True)
    confidence = db.Column(db.Float, nullable=True)
    created_at = db.Column(db.DateTime(timezone=True), nullable=False, default=_utcnow)

    email = db.relationship("Email", back_populates="extracted_entities")

    def __repr__(self) -> str:
        return f"<ExtractedEntity id={self.id!r} type={self.entity_type!r}>"


class EmailAnalysis(db.Model):
    """A persisted result of one analysis run for an email."""

    __tablename__ = "email_analyses"
    __table_args__ = (
        db.Index(
            "uq_email_analyses_unified_email",
            "email_id",
            unique=True,
            sqlite_where=db.text("analysis_kind = 'unified'"),
        ),
    )

    id = db.Column(db.Integer, primary_key=True)
    email_id = db.Column(
        db.Integer,
        db.ForeignKey("emails.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    predicted_category = db.Column(db.String(64), nullable=True)
    category_confidence = db.Column(db.Float, nullable=True)
    predicted_priority = db.Column(db.String(32), nullable=True)
    priority_confidence = db.Column(db.Float, nullable=True)
    urgency_score = db.Column(db.Float, nullable=True)
    urgency_reason = db.Column(db.Text, nullable=True)
    email_summary = db.Column(db.Text, nullable=True)
    extracted_action = db.Column(db.Text, nullable=True)
    model_version = db.Column(db.String(64), nullable=True)
    analysis_kind = db.Column(db.String(32), nullable=True, index=True)
    analyzed_at = db.Column(db.DateTime(timezone=True), nullable=False, default=_utcnow)

    email = db.relationship("Email", back_populates="analyses")

    def __repr__(self) -> str:
        return f"<EmailAnalysis id={self.id!r} email_id={self.email_id!r}>"


class Workflow(db.Model):
    """A human follow-up workflow associated with an email."""

    __tablename__ = "workflows"
    __table_args__ = (
        db.CheckConstraint(
            "workflow_status IN ('Pending', 'In Progress', 'Completed')",
            name="ck_workflows_status",
        ),
        db.Index(
            "uq_workflows_one_active_per_email",
            "email_id",
            unique=True,
            sqlite_where=db.text(
                "workflow_status IN ('Pending', 'In Progress')"
            ),
        ),
    )

    STATUS_PENDING = "Pending"
    STATUS_IN_PROGRESS = "In Progress"
    STATUS_COMPLETED = "Completed"

    id = db.Column(db.Integer, primary_key=True)
    email_id = db.Column(
        db.Integer,
        db.ForeignKey("emails.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    assigned_department = db.Column(db.String(100), nullable=True)
    recommended_action = db.Column(db.Text, nullable=True)
    recommended_department = db.Column(db.String(100), nullable=True)
    original_recommended_action = db.Column(db.Text, nullable=True)
    routing_reason = db.Column(db.Text, nullable=True)
    routing_confidence = db.Column(db.Float, nullable=True)
    routing_evidence = db.Column(db.Text, nullable=True)
    is_manually_overridden = db.Column(db.Boolean, nullable=False, default=False)
    manual_override_reason = db.Column(db.Text, nullable=True)
    workflow_status = db.Column(
        db.String(32), nullable=False, default=STATUS_PENDING, index=True
    )
    assigned_to = db.Column(
        db.Integer,
        db.ForeignKey("users.id", ondelete="SET NULL"),
        nullable=True,
        index=True,
    )
    created_at = db.Column(db.DateTime(timezone=True), nullable=False, default=_utcnow)
    updated_at = db.Column(
        db.DateTime(timezone=True), nullable=False, default=_utcnow, onupdate=_utcnow
    )
    completed_at = db.Column(db.DateTime(timezone=True), nullable=True)

    email = db.relationship("Email", back_populates="workflows")
    assignee = db.relationship(
        "User",
        back_populates="assigned_workflows",
        foreign_keys=[assigned_to],
    )
    changes = db.relationship(
        "WorkflowChange",
        back_populates="workflow",
        cascade="all, delete-orphan",
        passive_deletes=True,
        order_by="WorkflowChange.created_at, WorkflowChange.id",
    )

    def __repr__(self) -> str:
        return f"<Workflow id={self.id!r} status={self.workflow_status!r}>"


class WorkflowChange(db.Model):
    """Append-only audit entry for a manual workflow update."""

    __tablename__ = "workflow_changes"

    id = db.Column(db.Integer, primary_key=True)
    workflow_id = db.Column(
        db.Integer,
        db.ForeignKey("workflows.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    changed_by = db.Column(
        db.Integer,
        db.ForeignKey("users.id", ondelete="SET NULL"),
        nullable=True,
        index=True,
    )
    field_name = db.Column(db.String(64), nullable=False)
    previous_value = db.Column(db.Text, nullable=True)
    new_value = db.Column(db.Text, nullable=True)
    reason = db.Column(db.Text, nullable=False)
    created_at = db.Column(db.DateTime(timezone=True), nullable=False, default=_utcnow)

    workflow = db.relationship("Workflow", back_populates="changes")
    changed_by_user = db.relationship(
        "User",
        back_populates="workflow_changes",
        foreign_keys=[changed_by],
    )

    def __repr__(self) -> str:
        return f"<WorkflowChange id={self.id!r} field={self.field_name!r}>"


class EmailCorrection(db.Model):
    """A user's feedback about an email's category or priority."""

    __tablename__ = "email_corrections"

    id = db.Column(db.Integer, primary_key=True)
    email_id = db.Column(
        db.Integer,
        db.ForeignKey("emails.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    original_category = db.Column(db.String(64), nullable=True)
    corrected_category = db.Column(db.String(64), nullable=True)
    original_priority = db.Column(db.String(32), nullable=True)
    corrected_priority = db.Column(db.String(32), nullable=True)
    correction_reason = db.Column(db.Text, nullable=True)
    corrected_by = db.Column(
        db.Integer,
        db.ForeignKey("users.id", ondelete="SET NULL"),
        nullable=True,
        index=True,
    )
    created_at = db.Column(db.DateTime(timezone=True), nullable=False, default=_utcnow)

    email = db.relationship("Email", back_populates="corrections")
    corrector = db.relationship(
        "User",
        back_populates="corrections",
        foreign_keys=[corrected_by],
    )

    def __repr__(self) -> str:
        return f"<EmailCorrection id={self.id!r} email_id={self.email_id!r}>"


__all__ = [
    "Conversation",
    "Email",
    "EmailAnalysis",
    "EmailCorrection",
    "ExtractedEntity",
    "GmailConnection",
    "GmailSyncRun",
    "User",
    "Workflow",
    "WorkflowChange",
]
