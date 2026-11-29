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
from werkzeug.security import (
    generate_password_hash,
    check_password_hash
)

import joblib
import gzip
from pathlib import Path


# -------------------------------------------------
# APPLICATION CONFIGURATION
# -------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent

app = Flask(
    __name__,
    template_folder=str(BASE_DIR),
    static_folder=str(BASE_DIR)
)

app.config["SECRET_KEY"] = "kilimoai-development-secret-key"

app.config["SQLALCHEMY_DATABASE_URI"] = (
    "sqlite:///kilimoai.db"
)

app.config["SQLALCHEMY_TRACK_MODIFICATIONS"] = False

db = SQLAlchemy(app)


# -------------------------------------------------
# LOAD MACHINE LEARNING MODEL
# -------------------------------------------------

MODEL_PATH = BASE_DIR / "models" / "crop_recommendation_model.pkl.gz"

crop_model = None

if MODEL_PATH.exists():
    with gzip.open(MODEL_PATH, "rb") as model_file:
        crop_model = joblib.load(model_file)


# -------------------------------------------------
# DATABASE MODELS
# -------------------------------------------------

class User(db.Model):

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
        nullable=False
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
        lazy=True
    )


class FarmData(db.Model):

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
        nullable=False
    )


# -------------------------------------------------
# HOME PAGE
# -------------------------------------------------

@app.route("/")
def index():

    if "user_id" in session:
        return redirect(
            url_for("dashboard")
        )

    return redirect(
        url_for("login")
    )


# -------------------------------------------------
# USER REGISTRATION
# -------------------------------------------------

@app.route(
    "/register",
    methods=["GET", "POST"]
)
def register():

    if request.method == "POST":

        full_name = request.form["full_name"]
        email = request.form["email"]
        location = request.form["location"]

        password = request.form["password"]
        confirm_password = request.form[
            "confirm_password"
        ]

        # Check password confirmation
        if password != confirm_password:

            flash(
                "Passwords do not match.",
                "danger"
            )

            return redirect(
                url_for("register")
            )

        # Check if email already exists
        existing_user = User.query.filter_by(
            email=email
        ).first()

        if existing_user:

            flash(
                "Email already registered.",
                "danger"
            )

            return redirect(
                url_for("register")
            )

        # Hash password
        hashed_password = generate_password_hash(
            password
        )

        # Create new user
        user = User(
            full_name=full_name,
            email=email,
            password=hashed_password,
            location=location
        )

        db.session.add(user)
        db.session.commit()

        flash(
            "Registration successful. Please login.",
            "success"
        )

        return redirect(
            url_for("login")
        )

    return render_template(
        "register.html"
    )


# -------------------------------------------------
# LOGIN
# -------------------------------------------------

@app.route(
    "/login",
    methods=["GET", "POST"]
)
def login():

    if request.method == "POST":

        email = request.form["email"]

        password = request.form["password"]

        user = User.query.filter_by(
            email=email
        ).first()

        if user and check_password_hash(
            user.password,
            password
        ):

            session["user_id"] = user.id

            session["user_name"] = (
                user.full_name
            )

            return redirect(
                url_for("dashboard")
            )

        flash(
            "Invalid email or password.",
            "danger"
        )

    return render_template(
        "login.html"
    )


# -------------------------------------------------
# LOGOUT
# -------------------------------------------------

@app.route("/logout")
def logout():

    session.clear()

    flash(
        "You have been logged out.",
        "success"
    )

    return redirect(
        url_for("login")
    )


# -------------------------------------------------
# DASHBOARD
# -------------------------------------------------

@app.route("/dashboard")
def dashboard():

    if "user_id" not in session:

        return redirect(
            url_for("login")
        )

    user = User.query.get(
        session["user_id"]
    )

    records = FarmData.query.filter_by(
        user_id=user.id
    ).all()

    return render_template(
        "dashboard.html",
        user=user,
        records=records
    )


# -------------------------------------------------
# FARM DATA ENTRY
# -------------------------------------------------

@app.route(
    "/farm-data",
    methods=["GET", "POST"]
)
def farm_data():

    if "user_id" not in session:

        return redirect(
            url_for("login")
        )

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
                field: float(request.form[field])
                for field in fields
            }
        except (KeyError, TypeError, ValueError):
            flash(
                "Enter a valid number for every farm condition.",
                "danger"
            )
            return render_template("farm_data.html"), 400

        if crop_model is None:
            flash(
                "The recommendation model is not trained yet. "
                "Run train_model.py and try again.",
                "danger"
            )
            return render_template("farm_data.html"), 503

        nitrogen = values["nitrogen"]
        phosphorus = values["phosphorus"]
        potassium = values["potassium"]
        temperature = values["temperature"]
        humidity = values["humidity"]
        ph = values["ph"]
        rainfall = values["rainfall"]

        # Generate recommendation
        recommended_crop = None

        if crop_model:

            input_data = [[
                nitrogen, phosphorus, potassium, temperature,
                humidity, ph, rainfall
            ]]

            prediction = crop_model.predict(
                input_data
            )

            recommended_crop = prediction[0]

        # Save data
        farm_record = FarmData(

            nitrogen=nitrogen,

            phosphorus=phosphorus,

            potassium=potassium,

            temperature=temperature,

            humidity=humidity,

            ph=ph,

            rainfall=rainfall,

            recommended_crop=(
                recommended_crop
            ),

            user_id=session["user_id"]
        )

        db.session.add(
            farm_record
        )

        db.session.commit()

        return render_template(
            "result.html",
            crop=recommended_crop,
            farm=farm_record
        )

    return render_template(
        "farm_data.html"
    )


# -------------------------------------------------
# CROP RECOMMENDATION PAGE
# -------------------------------------------------

@app.route(
    "/crop-recommendation"
)
def crop_recommendation():

    if "user_id" not in session:

        return redirect(
            url_for("login")
        )

    records = FarmData.query.filter_by(
        user_id=session["user_id"]
    ).all()

    return render_template(
        "recomendation.html",
        records=records
    )


# -------------------------------------------------
# DISEASE DETECTION MODULE
# -------------------------------------------------

@app.route(
    "/disease-detection"
)
def disease_detection():

    if "user_id" not in session:

        return redirect(
            url_for("login")
        )

    return render_template(
        "disease_detection.html"
    )


# -------------------------------------------------
# DATABASE INITIALIZATION
# -------------------------------------------------

with app.app_context():

    db.create_all()


# -------------------------------------------------
# RUN APPLICATION
# -------------------------------------------------

if __name__ == "__main__":

    app.run(
        debug=True
    )