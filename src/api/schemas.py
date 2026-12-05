"""Request and response bodies of the API, with their size limits."""
from typing import Literal, Optional, Union

from pydantic import BaseModel, EmailStr, Field

# Input bounds. Friendly 400s for registration are raised in register(); these
# hard caps stop oversized payloads before they reach the database or prompts.
USERNAME_MIN, USERNAME_MAX = 3, 32
PASSWORD_MIN = 12
PROFILE_FIELD_MAX = 1000
MESSAGE_MAX = 10_000


class RegisterRequest(BaseModel):
    username: str = Field(max_length=256)
    password: str = Field(max_length=1024)
    email: Optional[EmailStr] = None


class UserPublic(BaseModel):
    id: int
    username: str
    email: Optional[str] = None
    role: Literal["patient", "clinician", "admin"] = "patient"


class TokenResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"


class PatientProfile(BaseModel):
    age: Optional[str] = Field(default=None, max_length=PROFILE_FIELD_MAX)
    sex: Optional[str] = Field(default=None, max_length=PROFILE_FIELD_MAX)
    duration: Optional[str] = Field(default=None, max_length=PROFILE_FIELD_MAX)
    conditions: Optional[str] = Field(default=None, max_length=PROFILE_FIELD_MAX)
    medications: Optional[str] = Field(default=None, max_length=PROFILE_FIELD_MAX)
    past_medications: Optional[str] = Field(default=None, max_length=PROFILE_FIELD_MAX)
    allergies: Optional[str] = Field(default=None, max_length=PROFILE_FIELD_MAX)


class ChatTurn(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(max_length=MESSAGE_MAX)


class ChatStreamRequest(BaseModel):
    conversation_id: Optional[Union[str, int]] = None
    message: str = Field(max_length=MESSAGE_MAX)
    patient_profile: Optional[PatientProfile] = None
    # DEPRECATED: server now uses DB history exclusively to prevent turn-forgery attacks.
    # Field is kept so old clients pass schema validation, but its value is ignored.
    history: list[ChatTurn] = Field(default_factory=list, max_length=50)
    mode: Literal["patient", "clinician"] = "patient"
    # Optional attached image as a data URL (PNG, JPEG or WebP, at most 5 MB).
    # The protected model never receives it; see src/security/image_guard.py.
    image: Optional[str] = Field(default=None, max_length=7_200_000)


class NewConversationRequest(BaseModel):
    title: Optional[str] = Field(default=None, max_length=200)
    patient_profile: Optional[PatientProfile] = None


class MedicationCheckRequest(BaseModel):
    medications: Optional[str] = Field(default=None, max_length=PROFILE_FIELD_MAX)
    conditions: Optional[str] = Field(default=None, max_length=PROFILE_FIELD_MAX)

