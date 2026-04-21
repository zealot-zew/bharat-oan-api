import uuid
import json
from datetime import datetime, timezone
from helpers.utils import get_logger
import httpx
from app.config import DEFAULT_HTTP_TIMEOUT
from pydantic import BaseModel, AnyHttpUrl, Field
from typing import List, Optional, Dict, Any, Literal
from pydantic_ai import ModelRetry, UnexpectedModelBehavior
from pydantic_ai.tools import RunContext
from agents.deps import FarmerContext   
import os
from langfuse import observe

logger = get_logger(__name__)

# --------------------------------------------------------------------------------------
# Grievance Types Mapping
# --------------------------------------------------------------------------------------
_GRIEVANCE_JSON_PATH = os.getenv("GRIEVANCE_TYPES_PATH", "assets/grievance_types.json")

def _load_grievance_mapping(path: str) -> Dict[str, str]:
    try:
        abs_path = os.path.abspath(path)
        if os.path.exists(abs_path):
            with open(abs_path, "r", encoding="utf-8") as f:
                data = json.load(f)
                if not isinstance(data, dict):
                    raise ValueError("grievance_types.json must be an object of {label: code}")
                return {str(k): str(v) for k, v in data.items()}
    except Exception as e:
        logger.error(f"Failed to load grievance mapping at '{path}': {e}")
        return {}

GRIEVANCE_MAPPING: Dict[str, str] = _load_grievance_mapping(_GRIEVANCE_JSON_PATH)
GRIEVANCE_TYPES: List[str] = list(GRIEVANCE_MAPPING.keys())

# --------------------------------------------------------------------------------------
# Basic Models (Shared)
# --------------------------------------------------------------------------------------

def generate_transaction_id(session_id: str, reg_no: str) -> str:
    """Generate a unique transaction ID for grievance operations."""
    return str(uuid.uuid5(uuid.NAMESPACE_DNS, (session_id + reg_no)))

class Descriptor(BaseModel):
    code: Optional[str] = None
    name: Optional[str] = None
    short_desc: Optional[str] = None
    long_desc: Optional[str] = None

    def __str__(self) -> str:
        if self.name:
            return self.name
        elif self.code:
            return self.code
        return ""

class Contact(BaseModel):
    phone: Optional[str] = None

class Person(BaseModel):
    name: Optional[str] = None

class Customer(BaseModel):
    person: Optional[Person] = None
    contact: Optional[Contact] = None

# --------------------------------------------------------------------------------------
# BAP Logic Models
# --------------------------------------------------------------------------------------

class TagItem(BaseModel):
    descriptor: Descriptor
    value: Optional[str] = None
    display: bool = True

    def __str__(self) -> str:
        desc_name = self.descriptor.name or self.descriptor.code or "Tag"
        return f"{desc_name}: {self.value}" if self.value else desc_name

class Tag(BaseModel):
    display: bool = True
    descriptor: Descriptor
    list: Optional[List[TagItem]] = None

    def __str__(self) -> str:
        if self.list:
            items_str = "\n".join(str(tag_item) for tag_item in self.list)
            return items_str
        return str(self.descriptor)

class GrievanceInitRequest(BaseModel):
    """GrievanceInitRequest model for initiating OTP for grievance check/submission.
    
    Args:
        registration_number (str): Registration number for PM Kisan
        transaction_id (str): Transaction ID generated for the session
    """
    transaction_id: str
    registration_number: str
    phone_number: str = ""
    
    def get_payload(self) -> Dict[str, Any]:
        now = datetime.now(timezone.utc)
        return {
            "context": {
                "domain": "schemes:vistaar",
                "action": "init",
                "version": "1.1.0",
                "bap_id": os.getenv("BAP_ID"),
                "bap_uri": os.getenv("BAP_URI"),
                "bpp_id": os.getenv("BPP_ID"),
                "bpp_uri": os.getenv("BPP_URI"),
                "transaction_id": self.transaction_id,
                "message_id": str(uuid.uuid4()),
                "timestamp": now.strftime('%Y-%m-%dT%H:%M:%S.%f')[:-3] + 'Z',
                "ttl": "PT10M",
                "location": {
                    "country": {"code": "IND"},
                    "city": {"code": "*"}
                }
            },
            "message": {
                "order": {
                    "provider": {"id": ""},
                    "items": [{"id": ""}],
                    "fulfillments": [
                        {
                            "customer": {
                                "person": {
                                    "name": "Customer Name",
                                    "tags": [
                                        {
                                            "display": True,
                                            "descriptor": {
                                                "name": "Registration Details",
                                                "code": "reg-details"
                                            },
                                            "list": [
                                                {
                                                    "descriptor": {
                                                        "name": "Registration Number",
                                                        "code": "reg-number"
                                                    },
                                                    "value": self.registration_number,
                                                    "display": True
                                                }
                                            ]
                                        }
                                    ]
                                },
                                "contact": {"phone": self.phone_number}
                            }
                        }
                    ]
                }
            }
        }

class GrievanceStatusRequest(BaseModel):
    """GrievanceStatusRequest model for checking or submitting with OTP.
    
    Args:
        transaction_id (str): Transaction ID
        otp (str): 4-digit OTP
        registration_number (str): Registration number
        grievance_type (Optional[str]): Type of grievance (for submission)
        grievance_description (Optional[str]): Description of grievance (for submission)
    """
    transaction_id: str
    otp: str
    registration_number: str
    grievance_type: Optional[str] = None
    grievance_description: Optional[str] = None
    
    def get_payload(self) -> Dict[str, Any]:
        now = datetime.now(timezone.utc)
        
        # Base status payload
        payload = {
            "context": {
                "domain": "schemes:vistaar",
                "action": "status",
                "version": "1.1.0",
                "bap_id": os.getenv("BAP_ID"),
                "bap_uri": os.getenv("BAP_URI"),
                "bpp_id": os.getenv("BPP_ID"),
                "bpp_uri": os.getenv("BPP_URI"),
                "transaction_id": self.transaction_id,
                "message_id": str(uuid.uuid4()),
                "timestamp": now.strftime('%Y-%m-%dT%H:%M:%S.%f')[:-3] + 'Z',
                "location": {
                    "country": {"code": "IND"},
                    "city": {"code": "*"}
                }
            },
            "message": {
                "order_id": self.otp
            }
        }
        
        # If grievance submission details are provided, we add them to the order tags
        if self.grievance_type and self.grievance_description:
            payload["message"]["order"] = {
                "fulfillments": [
                    {
                        "customer": {
                            "person": {
                                "tags": [
                                    {
                                        "descriptor": {"code": "grievance-details"},
                                        "list": [
                                            {"descriptor": {"code": "type"}, "value": self.grievance_type},
                                            {"descriptor": {"code": "description"}, "value": self.grievance_description},
                                            {"descriptor": {"code": "reg-number"}, "value": self.registration_number}
                                        ]
                                    }
                                ]
                            }
                        }
                    }
                ]
            }
            
        return payload

# Response Models (similar to scheme status)
class StatusItem(BaseModel):
    id: str
    descriptor: Optional[Descriptor] = None
    def __str__(self) -> str:
        return str(self.descriptor) if self.descriptor else f"Item ID: {self.id}"

class StatusProvider(BaseModel):
    id: str
    descriptor: Optional[Descriptor] = None
    def __str__(self) -> str:
        return str(self.descriptor) if self.descriptor else f"Provider ID: {self.id}"

class StatusOrder(BaseModel):
    id: Optional[str] = None
    state: Optional[str] = None
    provider: Optional[StatusProvider] = None
    items: Optional[List[StatusItem]] = None
    tags: Optional[List[Tag]] = None

    def __str__(self) -> str:
        lines = []
        if self.id:
            lines.append(f"Reference ID: {self.id}")
        if self.state:
            lines.append(f"Status: **{self.state}**")
        if self.tags:
            for tag in self.tags:
                tag_str = str(tag)
                if tag_str:
                    lines.append(f"\n{tag_str}")
        return "\n".join(lines)

class GrievanceResponse(BaseModel):
    context: Dict[str, Any]
    responses: List[Dict[str, Any]]

    def __str__(self) -> str:
        if not self.responses:
            return "No grievance information available."
        
        lines = []
        for resp in self.responses:
            msg = resp.get("message", {})
            order = msg.get("order")
            if order:
                try:
                    order_obj = StatusOrder.model_validate(order)
                    lines.append(str(order_obj))
                except:
                    lines.append("Received formatted information but failed to parse details.")
            else:
                # Handle direct message text if applicable
                lines.append(msg.get("text", "Processed successfully."))
        
        return "\n".join(lines) if lines else "Processed successfully."

# --------------------------------------------------------------------------------------
# Exported Tools
# --------------------------------------------------------------------------------------

@observe(name="tool:initiate_pmkisan_grievance", as_type="tool")
def initiate_pmkisan_grievance(ctx: RunContext[FarmerContext], reg_no: str) -> str:
    """Initiate a PM Kisan grievance process by sending an OTP to the farmer's registered mobile.
    
    Use this tool before submitting a grievance or checking its status to trigger OTP verification.

    Args:
        reg_no (str): PM Kisan registration number (11 digits).

    Returns:
        str: Outcome of the OTP initiation.
    """
    try:
        session_id = ctx.deps.session_id
        transaction_id = generate_transaction_id(session_id, reg_no)
        logger.info(f"[GRIEVANCE INIT] Transaction ID: {transaction_id}")
        
        payload = GrievanceInitRequest(
            registration_number=reg_no,
            transaction_id=transaction_id 
        ).get_payload()
        
        endpoint = os.getenv("BAP_ENDPOINT").rstrip("/") + "/init"
        
        response = httpx.post(
            endpoint,
            json=payload,
            timeout=DEFAULT_HTTP_TIMEOUT
        )
        
        if response.status_code != 200:
            return f"Service temporarily unavailable (Status: {response.status_code})."
        
        return "OTP has been sent to your registered mobile number. Please share the 4-digit OTP to proceed."
                
    except Exception as e:
        logger.error(f"Error in initiate_pmkisan_grievance: {e}")
        return "Failed to initiate OTP check. Please try again later."

@observe(name="tool:submit_pmkisan_grievance_with_otp", as_type="tool")
def submit_pmkisan_grievance_with_otp(
    ctx: RunContext[FarmerContext], 
    otp: str, 
    reg_no: str, 
    grievance_type: str, 
    grievance_description: str
) -> str:
    """Submit a new grievance to PM Kisan using the OTP received via SMS.
    
    Args:
        otp (str): 4-digit OTP received via SMS.
        reg_no (str): PM Kisan registration number.
        grievance_type (str): Human-friendly label (one of GRIEVANCE_TYPES).
        grievance_description (str): Detailed explanation of the issue.
    """
    try:
        if grievance_type not in GRIEVANCE_MAPPING:
            choices = '", "'.join(GRIEVANCE_TYPES)
            return f'Invalid type. Choose from: "{choices}".'

        otp_clean = str(otp).strip()
        if not otp_clean.isdigit() or len(otp_clean) != 4:
            raise ModelRetry("OTP must be 4 digits.")

        session_id = ctx.deps.session_id
        transaction_id = generate_transaction_id(session_id, reg_no)
        
        payload = GrievanceStatusRequest(
            transaction_id=transaction_id,
            otp=otp_clean,
            registration_number=reg_no,
            grievance_type=GRIEVANCE_MAPPING[grievance_type],
            grievance_description=grievance_description
        ).get_payload()
        
        endpoint = os.getenv("BAP_ENDPOINT").rstrip("/") + "/status" # Using status or confirm based on BAP spec
        
        response = httpx.post(
            endpoint,
            json=payload,
            timeout=DEFAULT_HTTP_TIMEOUT
        )
        
        if response.status_code != 200:
            return f"Submission failed (Status: {response.status_code})."

        try:
            res_json = response.json()
            grievance_resp = GrievanceResponse.model_validate(res_json)
            return str(grievance_resp)
        except:
            return "Grievance submitted successfully. Please note the reference ID if provided."

    except Exception as e:
        logger.error(f"Error in submit_pmkisan_grievance_with_otp: {e}")
        raise ModelRetry(f"Submission error: {str(e)}")

@observe(name="tool:check_pmkisan_grievance_status_with_otp", as_type="tool")
def check_pmkisan_grievance_status_with_otp(ctx: RunContext[FarmerContext], otp: str, reg_no: str) -> str:
    """Check the status of existing PM Kisan grievances using OTP.
    
    Args:
        otp (str): 4-digit OTP received via SMS.
        reg_no (str): PM Kisan registration number.
    """
    try:
        otp_clean = str(otp).strip()
        if not otp_clean.isdigit() or len(otp_clean) != 4:
            raise ModelRetry("OTP must be 4 digits.")

        session_id = ctx.deps.session_id
        transaction_id = generate_transaction_id(session_id, reg_no)
        
        payload = GrievanceStatusRequest(
            transaction_id=transaction_id,
            otp=otp_clean,
            registration_number=reg_no
        ).get_payload()
        
        endpoint = os.getenv("BAP_ENDPOINT").rstrip("/") + "/status"
        
        response = httpx.post(
            endpoint,
            json=payload,
            timeout=DEFAULT_HTTP_TIMEOUT
        )
        
        if response.status_code != 200:
            return f"Status check failed (Status: {response.status_code})."

        try:
            res_json = response.json()
            grievance_resp = GrievanceResponse.model_validate(res_json)
            return str(grievance_resp)
        except:
            return "Successfully retrieved status but format was unexpected."

    except Exception as e:
        logger.error(f"Error in check_pmkisan_grievance_status_with_otp: {e}")
        raise ModelRetry(f"Check error: {str(e)}")