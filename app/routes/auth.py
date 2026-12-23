"""Session-based sign-in and public non-administrator registration."""

import re
from urllib.parse import unquote, urlsplit

from flask import Blueprint, redirect, render_template, request, url_for
from flask_login import current_user, login_user, logout_user
from sqlalchemy import func, or_
from sqlalchemy.exc import IntegrityError

from ..extensions import db
from ..models import User

auth_bp = Blueprint("auth", __name__)
_EMAIL_PATTERN = re.compile(
    r"(?=.{1,254}$)(?=.{1,64}@)[A-Za-z0-9.!#$%&'*+/=?^_`{|}~-]+@"
    r"(?:[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?\.)+[A-Za-z]{2,63}"
)
_USERNAME_PATTERN = re.compile(r"[A-Za-z0-9_.-]{3,80}")


def _safe_next_url(value: str | None) -> str:
    if not value:
        return url_for("dashboard.overview")
    target = urlsplit(unquote(value))
    if (
        target.scheme
        or target.netloc
        or not target.path.startswith("/")
        or target.path.startswith("//")
        or "\\" in target.path
        or any(ord(character) < 32 for character in value)
    ):
        return url_for("dashboard.overview")
    return value


def _render_auth_page(template: str, page_title: str, **context: object):
    from .dashboard import _dashboard_stats

    return render_template(
        template,
        page_title=page_title,
        active_nav="",
        current_date="",
        search_value="",
        stats=_dashboard_stats(),
        auth_page=True,
        **context,
    )


@auth_bp.route("/login", methods=["GET", "POST"])
def login():
    if current_user.is_authenticated:
        return redirect(url_for("dashboard.overview"))

    error_message = None
    if request.method == "POST":
        identifier = (
            request.form.get("identifier") or request.form.get("username") or ""
        ).strip()
        password = request.form.get("password", "")
        user = User.query.filter(
            or_(
                func.lower(User.username) == identifier.casefold(),
                func.lower(User.email) == identifier.casefold(),
            )
        ).first()
        if (
            user is None
            or not user.is_active
            or not user.check_password(password)
        ):
            error_message = "The email/username or password is incorrect."
        else:
            login_user(
                user,
                remember=request.form.get("remember_me") == "on",
                fresh=True,
            )
            return redirect(_safe_next_url(request.form.get("next")))

    return _render_auth_page(
        "login.html",
        "Sign in",
        error_message=error_message,
        next_url=_safe_next_url(request.args.get("next")),
    )


@auth_bp.route("/signup", methods=["GET", "POST"])
def signup():
    if current_user.is_authenticated:
        return redirect(url_for("dashboard.overview"))

    errors: list[str] = []
    values = {"full_name": "", "username": "", "email": ""}
    next_value = (
        request.form.get("next")
        if request.method == "POST"
        else request.args.get("next")
    )
    next_url = _safe_next_url(next_value)
    if request.method == "POST":
        full_name = " ".join(request.form.get("full_name", "").split())
        username = request.form.get("username", "").strip().lower()
        email = request.form.get("email", "").strip().lower()
        password = request.form.get("password", "")
        confirmation = request.form.get("confirm_password", "")
        values = {"full_name": full_name, "username": username, "email": email}

        if not full_name or len(full_name) > 120:
            errors.append("Enter a full name of no more than 120 characters.")
        if not _USERNAME_PATTERN.fullmatch(username):
            errors.append(
                "Username must be 3-80 characters using letters, numbers, dots, "
                "underscores, or hyphens."
            )
        if not _EMAIL_PATTERN.fullmatch(email):
            errors.append("Enter a valid email address.")
        if (
            len(password) < 12
            or len(password) > 128
            or not re.search(r"[A-Za-z]", password)
            or not re.search(r"\d", password)
        ):
            errors.append(
                "Password must be 12-128 characters and include a letter and a number."
            )
        if password != confirmation:
            errors.append("Password and confirmation do not match.")

        if username and email:
            username_key = username.casefold()
            email_key = email.casefold()
            existing_user = User.query.filter(
                or_(
                    func.lower(User.username).in_((username_key, email_key)),
                    func.lower(User.email).in_((username_key, email_key)),
                )
            ).first()
            if existing_user is not None:
                if existing_user.username.casefold() == username_key:
                    errors.append("That username is already in use.")
                if existing_user.email.casefold() == email_key:
                    errors.append("That email address is already in use.")
                if not errors:
                    errors.append("That username or email address is already in use.")

        if not errors:
            user = User(
                full_name=full_name,
                username=username,
                email=email,
                is_admin=False,
            )
            user.set_password(password)
            db.session.add(user)
            try:
                db.session.commit()
            except IntegrityError:
                db.session.rollback()
                errors.append("That username or email address is already in use.")
            else:
                login_user(user, remember=False, fresh=True)
                return redirect(next_url)

    return _render_auth_page(
        "signup.html",
        "Create your account",
        errors=errors,
        values=values,
        next_url=next_url,
    )


@auth_bp.post("/logout")
def logout():
    logout_user()
    return redirect(url_for("dashboard.overview"))


__all__ = ["auth_bp"]
