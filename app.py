
import os
import gzip
import logging
from pathlib import Path
from math import isfinite

import joblib

from flask import (
    Flask,
    render_template,
    request,
    redirect,
    url_for,
    session,
    flash
)

from flask_sqlalchemy import SQLAlchemy
from sqlalchemy import text
from sqlalchemy.exc import IntegrityError, SQLAlchemyError
from werkzeug.security import generate_password_hash, check_password_hash


# =================================================
# APPLICATION CONFIGURATION
# =================================================

BASE_DIR = Path(__file__).resolve().parent

logging.basicConfig(
    level=os.environ.get("LOG_LEVEL", "INFO")
)

logger = logging.getLogger(__name__)

app = Flask(
    __name__,
    template_folder=str(BASE_DIR),
    static_folder=str(BASE_DIR)
)

# =================================================
# SECRET KEY CONFIGURATION
# =================================================

secret_key = os.environ.get("SECRET_KEY")

if secret_key:
    secret_key = secret_key.strip()

if not secret_key:
    logger.critical(
        "SECRET_KEY NOT FOUND. "
        "Check Environment Variables on Render Web Service."
    )
    raise RuntimeError("SECRET_KEY missing from Render.")

app.config["SECRET_KEY"] = secret_key

logger.info("SECRET_KEY successfully loaded.")

# DATABASE CONFIGURATION
database_url = os.environ.get("DATABASE_URL", "").strip()

if not database_url:
    if os.environ.get("RENDER"):
        raise RuntimeError("DATABASE_URL missing from Render.")

    database_url = f"sqlite:///{(BASE_DIR / 'kilimoai.db').as_posix()}"

# Fix older PostgreSQL URL format
if database_url.startswith("postgres://"):
    database_url = database_url.replace(
        "postgres://",
        "postgresql://",
        1
    )

app.config["SQLALCHEMY_DATABASE_URI"] = database_url

app.config["SQLALCHEMY_TRACK_MODIFICATIONS"] = False

app.config["SQLALCHEMY_ENGINE_OPTIONS"] = {
    "pool_pre_ping": True,
    "pool_recycle": 300
}

# SESSION SECURITY
app.config.update(
    SESSION_COOKIE_HTTPONLY=True,
    SESSION_COOKIE_SAMESITE="Lax",
    SESSION_COOKIE_SECURE=bool(os.environ.get("RENDER")),
    PERMANENT_SESSION_LIFETIME=604800
)

db = SQLAlchemy(app)


# =================================================
# MACHINE LEARNING MODEL
# =================================================

MODEL_PATH = (
    BASE_DIR /
    "models" /
    "crop_recommendation_model.pkl.gz"
)

crop_model = None

try:
    if MODEL_PATH.exists():

        with gzip.open(MODEL_PATH, "rb") as model_file:
            crop_model = joblib.load(model_file)

        logger.info("Crop recommendation model loaded.")

    else:
        logger.warning("Crop model not found: %s", MODEL_PATH)

except Exception:
    logger.exception("Model loading failed.")
    crop_model = None


# =================================================
# DATABASE MODELS
# =================================================

class User(db.Model):

    __tablename__ = "user"

    id = db.Column(
        db.Integer,
        primary_key=True
    )

    full_name = db.Column(
        db.String(100),
        nullable=False
    )

    email = db.Column(
        db.String(120),
        unique=True,
        nullable=False,
        index=True
    )

    password = db.Column(
        db.String(255),
        nullable=False
    )

    location = db.Column(
        db.String(100)
    )

    farm_data = db.relationship(
        "FarmData",
        backref="farmer",
        lazy=True,
        cascade="all, delete-orphan"
    )


class FarmData(db.Model):

    __tablename__ = "farm_data"

    id = db.Column(
        db.Integer,
        primary_key=True
    )

    nitrogen = db.Column(
        db.Float,
        nullable=False
    )

    phosphorus = db.Column(
        db.Float,
        nullable=False
    )

    potassium = db.Column(
        db.Float,
        nullable=False
    )

    temperature = db.Column(
        db.Float,
        nullable=False
    )

    humidity = db.Column(
        db.Float,
        nullable=False
    )

    ph = db.Column(
        db.Float,
        nullable=False
    )

    rainfall = db.Column(
        db.Float,
        nullable=False
    )

    recommended_crop = db.Column(
        db.String(100)
    )

    user_id = db.Column(
        db.Integer,
        db.ForeignKey("user.id"),
        nullable=False,
        index=True
    )


# =================================================
# HELPER FUNCTIONS
# =================================================

def current_user():

    user_id = session.get("user_id")

    if not user_id:
        return None

    user = db.session.get(User, user_id)

    if user is None:
        session.clear()

    return user


def login_required_redirect():

    if current_user() is None:

        flash(
            "Please log in to continue.",
            "warning"
        )

        return redirect(url_for("login"))

    return None


# =================================================
# HOME PAGE
# =================================================

@app.route("/")
def index():

    if current_user():
        return redirect(url_for("dashboard"))

    return redirect(url_for("login"))


# =================================================
# REGISTRATION
# =================================================

@app.route("/register", methods=["GET", "POST"])
def register():

    if request.method == "POST":

        full_name = request.form.get(
            "full_name", ""
        ).strip()

        email = request.form.get(
            "email", ""
        ).strip().lower()

        location = request.form.get(
            "location", ""
        ).strip()

        password = request.form.get(
            "password", ""
        )

        confirm_password = request.form.get(
            "confirm_password", ""
        )

        if not full_name or not email or not password:

            flash(
                "Please complete all required fields.",
                "danger"
            )

            return redirect(url_for("register"))

        if (
            len(full_name) > 100
            or len(email) > 120
            or len(location) > 100
        ):

            flash(
                "One or more fields are too long.",
                "danger"
            )

            return redirect(url_for("register"))

        if password != confirm_password:

            flash(
                "Passwords do not match.",
                "danger"
            )

            return redirect(url_for("register"))

        if len(password) < 8:

            flash(
                "Password must contain at least 8 characters.",
                "danger"
            )

            return redirect(url_for("register"))

        existing_user = User.query.filter_by(
            email=email
        ).first()

        if existing_user:

            flash(
                "Email already registered. Please log in.",
                "warning"
            )

            return redirect(url_for("login"))

        user = User(
            full_name=full_name,
            email=email,
            password=generate_password_hash(password),
            location=location or None
        )

        try:

            db.session.add(user)
            db.session.commit()

        except IntegrityError:

            db.session.rollback()

            flash(
                "That email address is already registered.",
                "warning"
            )

            return redirect(url_for("login"))

        except SQLAlchemyError:

            db.session.rollback()

            logger.exception("Registration database error.")

            flash(
                "Registration could not be completed. Try again.",
                "danger"
            )

            return redirect(url_for("register"))

        flash(
            "Registration successful. Please log in.",
            "success"
        )

        return redirect(url_for("login"))

    return render_template("register.html")


# =================================================
# LOGIN
# =================================================

@app.route("/login", methods=["GET", "POST"])
def login():

    if request.method == "POST":

        email = request.form.get(
            "email", ""
        ).strip().lower()

        password = request.form.get(
            "password", ""
        )

        user = None

        if email:
            user = User.query.filter_by(
                email=email
            ).first()

        if user and check_password_hash(
            user.password,
            password
        ):

            session.clear()

            session["user_id"] = user.id
            session["user_name"] = user.full_name

            session.permanent = True

            return redirect(url_for("dashboard"))

        flash(
            "Invalid email or password.",
            "danger"
        )

    return render_template("login.html")


# =================================================
# LOGOUT
# =================================================

@app.route("/logout")
def logout():

    session.clear()

    flash(
        "You have been logged out.",
        "success"
    )

    return redirect(url_for("login"))


# =================================================
# DASHBOARD
# =================================================

@app.route("/dashboard")
def dashboard():

    response = login_required_redirect()

    if response:
        return response

    user = current_user()

    records = FarmData.query.filter_by(
        user_id=user.id
    ).order_by(
        FarmData.id.desc()
    ).all()

    return render_template(
        "dashboard.html",
        user=user,
        records=records
    )


# =================================================
# FARM DATA AND CROP RECOMMENDATION
# =================================================

@app.route("/farm-data", methods=["GET", "POST"])
def farm_data():

    response = login_required_redirect()

    if response:
        return response

    if request.method == "POST":

        fields = [
            "nitrogen",
            "phosphorus",
            "potassium",
            "temperature",
            "humidity",
            "ph",
            "rainfall"
        ]

        try:

            values = {
                field: float(request.form.get(field, ""))
                for field in fields
            }

            if not all(
                isfinite(value)
                for value in values.values()
            ):
                raise ValueError("Invalid numerical values.")

        except (TypeError, ValueError):

            flash(
                "Enter valid numbers for all farm conditions.",
                "danger"
            )

            return render_template("farm_data.html"), 400

        if crop_model is None:

            flash(
                "Crop recommendation model is unavailable.",
                "danger"
            )

            return render_template("farm_data.html"), 503

        input_data = [[
            values["nitrogen"],
            values["phosphorus"],
            values["potassium"],
            values["temperature"],
            values["humidity"],
            values["ph"],
            values["rainfall"]
        ]]

        try:

            recommended_crop = str(
                crop_model.predict(input_data)[0]
            )

            record = FarmData(

                nitrogen=values["nitrogen"],
                phosphorus=values["phosphorus"],
                potassium=values["potassium"],
                temperature=values["temperature"],
                humidity=values["humidity"],
                ph=values["ph"],
                rainfall=values["rainfall"],

                recommended_crop=recommended_crop,

                user_id=session["user_id"]
            )

            db.session.add(record)

            db.session.commit()

        except SQLAlchemyError:

            db.session.rollback()

            logger.exception("Farm data database error.")

            flash(
                "Recommendation generated, but saving failed.",
                "danger"
            )

            return redirect(url_for("farm_data"))

        except Exception:

            db.session.rollback()

            logger.exception("Crop prediction failed.")

            flash(
                "Recommendation could not be processed.",
                "danger"
            )

            return redirect(url_for("farm_data"))

        return render_template(
            "result.html",
            crop=recommended_crop,
            farm=record
        )

    return render_template("farm_data.html")


# =================================================
# CROP RECOMMENDATION HISTORY
# =================================================

@app.route("/crop-recommendation")
def crop_recommendation():

    response = login_required_redirect()

    if response:
        return response

    records = FarmData.query.filter_by(
        user_id=session["user_id"]
    ).order_by(
        FarmData.id.desc()
    ).all()

    return render_template(
        "recomendation.html",
        records=records
    )


# =================================================
# DISEASE DETECTION
# =================================================

@app.route("/disease-detection")
def disease_detection():

    response = login_required_redirect()

    if response:
        return response

    return render_template(
        "disease_detection.html"
    )


# =================================================
# DATABASE HEALTH CHECK
# =================================================

@app.route("/health")
def health():

    try:

        db.session.execute(
            text("SELECT 1")
        )

        return {
            "status": "ok",
            "database": "connected"
        }, 200

    except SQLAlchemyError:

        db.session.rollback()

        logger.exception("Database health check failed.")

        return {
            "status": "error",
            "database": "unavailable"
        }, 503


# =================================================
# DATABASE INITIALIZATION
# =================================================

with app.app_context():

    try:

        db.create_all()

        logger.info(
            "Database tables ready. Backend: %s",
            db.engine.url.get_backend_name()
        )

    except SQLAlchemyError:

        logger.exception(
            "Database initialization failed."
        )

        raise


# =================================================
# RUN APPLICATION
# =================================================

if __name__ == "__main__":

    app.run(
        host="0.0.0.0",
        port=int(os.environ.get("PORT", 5000)),
        debug=False
    )
