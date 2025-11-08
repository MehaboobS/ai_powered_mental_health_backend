from passlib.context import CryptContext
from jose import JWTError, jwt
from datetime import datetime, timedelta

# Use Argon2 instead of bcrypt
pwd_context = CryptContext(schemes=["argon2"], deprecated="auto")

SECRET_KEY = "super_secret_mental_wellness_key"
ALGORITHM = "HS256"
ACCESS_TOKEN_EXPIRE_MINUTES = 60


# ---------------- Password Hashing & Verification ----------------
def hash_password(password: str) -> str:
    """Hash the password using Argon2."""
    return pwd_context.hash(password)


def verify_password(plain_password: str, hashed_password: str) -> bool:
    """Verify a plain password against its hash."""
    return pwd_context.verify(plain_password, hashed_password)


# ---------------- JWT Token Handling ----------------
def create_access_token(data: dict, expires_delta: timedelta = None) -> str:
    """Generate a JWT token for user authentication."""
    to_encode = data.copy()
    expire = datetime.utcnow() + (expires_delta or timedelta(minutes=ACCESS_TOKEN_EXPIRE_MINUTES))
    to_encode.update({"exp": expire})
    return jwt.encode(to_encode, SECRET_KEY, algorithm=ALGORITHM)
