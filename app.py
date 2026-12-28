import logging
import os
import re
import uuid
from functools import wraps
from pathlib import Path

import mysql.connector
from flask import (
    Flask,
    abort,
    flash,
    redirect,
    render_template,
    send_from_directory,
    session,
    url_for,
)
from flask_wtf import FlaskForm
from flask_wtf.csrf import CSRFProtect
from mysql.connector import IntegrityError, Error as MySQLError
from werkzeug.security import check_password_hash, generate_password_hash
from werkzeug.utils import secure_filename
from wtforms import FileField, IntegerField, PasswordField, StringField, SubmitField, TextAreaField
from wtforms.validators import DataRequired, EqualTo, Length, NumberRange, Regexp

from ml import DatasetError, train_and_evaluate
from terrorism_classifier import (
    TerrorismDatasetError,
    has_message_label_columns,
    predict_message,
    train_message_classifier,
    train_sarcasm_classifier,
)


class RegistrationForm(FlaskForm):
    name = StringField("Full name", validators=[DataRequired(), Length(max=100)])
    email = StringField(
        "Email",
        validators=[
            DataRequired(),
            Length(max=254),
            Regexp(r"^[^@\s]+@[^@\s]+\.[^@\s]+$", message="Enter a valid email address."),
        ],
    )
    password = PasswordField(
        "Password", validators=[DataRequired(), Length(min=8, max=128)]
    )
    confirm_password = PasswordField(
        "Confirm password",
        validators=[DataRequired(), EqualTo("password", message="Passwords must match.")],
    )
    submit = SubmitField("Create account")


class LoginForm(FlaskForm):
    email = StringField("Email", validators=[DataRequired(), Length(max=254)])
    password = PasswordField("Password", validators=[DataRequired()])
    submit = SubmitField("Log in")


class DatasetForm(FlaskForm):
    dataset = FileField("CSV dataset", validators=[DataRequired()])
    test_percent = IntegerField(
        "Testing data (%)", default=20, validators=[NumberRange(min=10, max=50)]
    )
    neighbors = IntegerField(
        "K neighbors", default=5, validators=[NumberRange(min=1, max=25)]
    )
    submit = SubmitField("Run KNN analysis")


class MessagePredictionForm(FlaskForm):
    message = TextAreaField(
        "Social media message to classify",
        validators=[DataRequired(), Length(max=5000)],
    )
    submit = SubmitField("Prediction")


def create_app(config=None):
    app = Flask(__name__, instance_relative_config=True)
    app.config.from_mapping(
        SECRET_KEY=os.environ.get("SECRET_KEY", "change-this-development-secret"),
        MYSQL_HOST=os.environ.get("MYSQL_HOST", "localhost"),
        MYSQL_PORT=int(os.environ.get("MYSQL_PORT", "3306")),
        MYSQL_USER=os.environ.get("MYSQL_USER", "root"),
        MYSQL_PASSWORD=os.environ.get("MYSQL_PASSWORD", "root"),
        MYSQL_DATABASE=os.environ.get(
            "MYSQL_DATABASE", "cyber_terrorism_detection"
        ),
        MAX_CONTENT_LENGTH=200 * 1024 * 1024,
    )
    if config:
        app.config.update(config)
    CSRFProtect(app)

    instance_path = Path(app.instance_path)
    app.config.setdefault("UPLOAD_FOLDER", instance_path / "uploads")
    app.config.setdefault("RESULT_FOLDER", instance_path / "results")
    app.config.setdefault(
        "DEFAULT_MESSAGE_MODEL_PATH",
        app.config["RESULT_FOLDER"]
        / "default_models"
        / "sarcasm"
        / "message_classifier.joblib",
    )
    app.config.setdefault(
        "DEFAULT_SARCASM_DATASET_PATH",
        Path(app.root_path) / "Sarcasm_Headlines_Dataset.json",
    )
    app.config["UPLOAD_FOLDER"].mkdir(parents=True, exist_ok=True)
    app.config["RESULT_FOLDER"].mkdir(parents=True, exist_ok=True)
    app.logger.setLevel(logging.INFO)

    def connect_db():
        return mysql.connector.connect(
            host=app.config["MYSQL_HOST"],
            port=app.config["MYSQL_PORT"],
            user=app.config["MYSQL_USER"],
            password=app.config["MYSQL_PASSWORD"],
            database=app.config["MYSQL_DATABASE"],
        )

    def login_required(view):
        @wraps(view)
        def wrapped_view(**kwargs):
            if "user_id" not in session:
                flash("Please log in to continue.", "warning")
                return redirect(url_for("login"))
            return view(**kwargs)

        return wrapped_view

    def get_message_model():
        model_info = session.get("terrorism_model")
        latest_run = session.get("latest_run") or {}
        if model_info:
            run_id = model_info.get("run_id", "")
            if (
                re.fullmatch(r"[0-9a-f]{32}", run_id)
                and model_info.get("run_id") == latest_run.get("run_id")
            ):
                model_path = (
                    app.config["RESULT_FOLDER"]
                    / run_id
                    / "message_classifier.joblib"
                )
                if model_path.is_file():
                    return model_info, model_path
            session.pop("terrorism_model", None)

        default_model_path = Path(app.config["DEFAULT_MESSAGE_MODEL_PATH"])
        dataset_path = Path(app.config["DEFAULT_SARCASM_DATASET_PATH"])
        if not default_model_path.is_file() and not app.testing and dataset_path.is_file():
            app.logger.info("Training the default sarcasm model from %s.", dataset_path.name)
            train_sarcasm_classifier(dataset_path, default_model_path)
        if default_model_path.is_file():
            return {
                "classification_mode": "sarcasm_binary",
                "filename": dataset_path.name,
                "source_name": "Sarcasm Headlines Dataset",
            }, default_model_path
        return None, None

    @app.cli.command("init-db")
    def init_db():
        """Create the application user table in the configured MySQL database."""
        connection = connect_db()
        try:
            cursor = connection.cursor()
            cursor.execute(
                """
                CREATE TABLE IF NOT EXISTS users (
                    id INT AUTO_INCREMENT PRIMARY KEY,
                    name VARCHAR(100) NOT NULL,
                    email VARCHAR(254) NOT NULL UNIQUE,
                    password_hash VARCHAR(255) NOT NULL,
                    created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP
                ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4
                """
            )
            connection.commit()
            cursor.close()
        finally:
            connection.close()
        print("MySQL users table is ready.")

    @app.get("/")
    def index():
        if "user_id" in session:
            return redirect(url_for("dashboard"))
        return redirect(url_for("register"))

    @app.route("/register", methods=["GET", "POST"])
    def register():
        form = RegistrationForm()
        if form.validate_on_submit():
            email = form.email.data.strip().lower()
            connection = None
            cursor = None
            try:
                connection = connect_db()
                cursor = connection.cursor()
                cursor.execute("SELECT id FROM users WHERE email = %s", (email,))
                if cursor.fetchone():
                    form.email.errors.append("An account with this email already exists.")
                else:
                    cursor.execute(
                        "INSERT INTO users (name, email, password_hash) VALUES (%s, %s, %s)",
                        (
                            form.name.data.strip(),
                            email,
                            generate_password_hash(form.password.data),
                        ),
                    )
                    connection.commit()
                    flash("Your account is ready. Please log in.", "success")
                    return redirect(url_for("login"))
            except IntegrityError:
                if connection:
                    connection.rollback()
                form.email.errors.append("An account with this email already exists.")
            except MySQLError:
                app.logger.exception("Could not create a user account.")
                flash("Could not reach MySQL. Check the database setup and try again.", "danger")
            finally:
                if cursor:
                    cursor.close()
                if connection:
                    connection.close()
        return render_template("register.html", form=form)

    @app.route("/login", methods=["GET", "POST"])
    def login():
        form = LoginForm()
        if form.validate_on_submit():
            connection = None
            cursor = None
            database_unavailable = False
            try:
                connection = connect_db()
                cursor = connection.cursor(dictionary=True)
                cursor.execute(
                    "SELECT id, name, email, password_hash FROM users WHERE email = %s",
                    (form.email.data.strip().lower(),),
                )
                user = cursor.fetchone()
            except MySQLError:
                app.logger.exception("Could not query MySQL during login.")
                flash("Could not reach MySQL. Check the database setup and try again.", "danger")
                database_unavailable = True
                user = None
            finally:
                if cursor:
                    cursor.close()
                if connection:
                    connection.close()

            if user and check_password_hash(user["password_hash"], form.password.data):
                session.clear()
                session["user_id"] = user["id"]
                session["user_name"] = user["name"]
                return redirect(url_for("dashboard"))
            if not database_unavailable:
                flash("Email or password is incorrect.", "danger")
        return render_template("login.html", form=form)

    @app.post("/logout")
    @login_required
    def logout():
        session.clear()
        flash("You have been logged out.", "info")
        return redirect(url_for("login"))

    @app.route("/dashboard", methods=["GET", "POST"])
    @login_required
    def dashboard():
        form = DatasetForm()
        if form.validate_on_submit():
            uploaded = form.dataset.data
            if not uploaded or Path(uploaded.filename or "").suffix.lower() != ".csv":
                flash("Choose a CSV file to analyze.", "danger")
                return render_template("dashboard.html", form=form, result=session.get("latest_run"))

            run_id = uuid.uuid4().hex
            safe_name = secure_filename(uploaded.filename) or "dataset.csv"
            upload_path = app.config["UPLOAD_FOLDER"] / f"{run_id}_{safe_name}"
            result_dir = app.config["RESULT_FOLDER"] / run_id
            result_dir.mkdir(parents=True, exist_ok=False)
            uploaded.save(upload_path)
            session.pop("terrorism_model", None)
            session.pop("terrorism_prediction", None)
            try:
                if has_message_label_columns(upload_path):
                    result = train_message_classifier(
                        upload_path,
                        result_dir / "message_classifier.joblib",
                        test_size=form.test_percent.data / 100,
                        neighbors=form.neighbors.data,
                    )
                    session["terrorism_model"] = {
                        "run_id": run_id,
                        **result,
                    }
                    flash("KNN message analysis completed. You can now predict a message.", "success")
                else:
                    result = train_and_evaluate(
                        upload_path,
                        result_dir,
                        test_size=form.test_percent.data / 100,
                        neighbors=form.neighbors.data,
                    )
                    flash("KNN analysis completed successfully.", "success")
            except (DatasetError, TerrorismDatasetError) as error:
                app.logger.info("Dataset rejected: %s", error)
                flash(str(error), "danger")
                return render_template("dashboard.html", form=form, result=session.get("latest_run"))
            except (OSError, ValueError) as error:
                app.logger.exception("Dataset processing failed.")
                flash(f"Could not process this dataset: {error}", "danger")
                return render_template("dashboard.html", form=form, result=session.get("latest_run"))

            result["run_id"] = run_id
            result["filename"] = safe_name
            session["latest_run"] = result
            return redirect(url_for("dashboard"))

        return render_template("dashboard.html", form=form, result=session.get("latest_run"))

    @app.get("/sentiment")
    @login_required
    def sentiment_page():
        model_info, _ = get_message_model()
        if not model_info:
            session.pop("terrorism_prediction", None)
        return render_template(
            "sentiment.html",
            prediction_form=MessagePredictionForm(),
            training_form=DatasetForm(),
            model_info=model_info,
            prediction=session.get("terrorism_prediction"),
        )

    @app.post("/sentiment/train")
    @login_required
    def train_terrorism_message_model():
        form = DatasetForm()
        if not form.validate_on_submit():
            flash("Choose a valid labeled CSV and training settings.", "danger")
            return redirect(url_for("sentiment_page"))

        uploaded = form.dataset.data
        if not uploaded or Path(uploaded.filename or "").suffix.lower() != ".csv":
            flash("Choose a CSV file to train the classifier.", "danger")
            return redirect(url_for("sentiment_page"))

        run_id = uuid.uuid4().hex
        safe_name = secure_filename(uploaded.filename) or "dataset.csv"
        upload_path = app.config["UPLOAD_FOLDER"] / f"{run_id}_{safe_name}"
        result_dir = app.config["RESULT_FOLDER"] / run_id
        result_dir.mkdir(parents=True, exist_ok=False)
        uploaded.save(upload_path)

        try:
            if not has_message_label_columns(upload_path):
                flash(
                    "This CSV cannot train the message classifier. It must have "
                    "a message/text/tweet column, a label/labels column, and "
                    "a supported pair of labels.",
                    "danger",
                )
                return redirect(url_for("sentiment_page"))
            result = train_message_classifier(
                upload_path,
                result_dir / "message_classifier.joblib",
                test_size=form.test_percent.data / 100,
                neighbors=form.neighbors.data,
            )
        except (DatasetError, TerrorismDatasetError) as error:
            app.logger.info("Dataset rejected: %s", error)
            flash(str(error), "danger")
            return redirect(url_for("sentiment_page"))
        except (OSError, ValueError) as error:
            app.logger.exception("Dataset processing failed.")
            flash(f"Could not process this dataset: {error}", "danger")
            return redirect(url_for("sentiment_page"))

        result["run_id"] = run_id
        result["filename"] = safe_name
        session["terrorism_model"] = {"run_id": run_id, **result}
        session["latest_run"] = result
        session.pop("terrorism_prediction", None)
        flash("KNN message analysis completed. You can now predict a message.", "success")
        return redirect(url_for("sentiment_page"))

    @app.post("/sentiment/predict")
    @login_required
    def predict_terrorism_message():
        form = MessagePredictionForm()
        model_info, model_path = get_message_model()
        if not model_info or not model_path:
            return redirect(url_for("sentiment_page"))
        if not form.validate_on_submit():
            flash("Enter a message of up to 5,000 characters to classify.", "danger")
            return redirect(url_for("sentiment_page"))

        try:
            prediction = predict_message(model_path, form.message.data.strip())
        except (OSError, ValueError) as error:
            app.logger.exception("Terrorism message prediction failed.")
            flash(f"Could not classify this message: {error}", "danger")
            return redirect(url_for("sentiment_page"))
        session["terrorism_prediction"] = prediction
        return redirect(url_for("sentiment_page"))

    @app.get("/download/<run_id>/<kind>")
    @login_required
    def download_result(run_id, kind):
        if not re.fullmatch(r"[0-9a-f]{32}", run_id) or kind not in {
            "train",
            "test",
            "graph",
        }:
            abort(404)
        latest_run = session.get("latest_run") or {}
        if latest_run.get("run_id") != run_id:
            abort(404)
        filename = {
            "train": "training.csv",
            "test": "testing.csv",
            "graph": "knn_results.png",
        }[kind]
        directory = app.config["RESULT_FOLDER"] / run_id
        if not (directory / filename).is_file():
            abort(404)
        return send_from_directory(directory, filename, as_attachment=kind != "graph")

    @app.errorhandler(413)
    def file_too_large(_error):
        flash("The uploaded file is too large. The maximum size is 200 MB.", "danger")
        return redirect(url_for("dashboard"))

    return app


app = create_app()


if __name__ == "__main__":
    app.run(debug=os.environ.get("FLASK_DEBUG") == "1")
