import sqlite3
import hashlib

DB_NAME = "users.db"

# ------------------------------
# Password hashing
# ------------------------------
def hash_password(password):
    return hashlib.sha256(password.encode()).hexdigest()

# ------------------------------
# Register user
# ------------------------------
def register_user(name, email, password):
    try:
        conn = sqlite3.connect(DB_NAME)
        c = conn.cursor()

        hashed = hash_password(password)

        c.execute(
            "INSERT INTO users (name, email, password) VALUES (?, ?, ?)",
            (name, email, hashed)
        )

        conn.commit()
        conn.close()
        return True

    except sqlite3.IntegrityError:
        return False


# ------------------------------
# Login user
# ------------------------------
def login_user(email, password):
    conn = sqlite3.connect(DB_NAME)
    c = conn.cursor()

    hashed = hash_password(password)

    c.execute(
        "SELECT * FROM users WHERE email = ? AND password = ?",
        (email, hashed)
    )

    user = c.fetchone()
    conn.close()

    return user is not None
