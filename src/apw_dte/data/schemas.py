"""Data schemas using Pydantic for type safety and validation."""

from datetime import datetime, time
from enum import Enum
from typing import Optional, Set, List
from pydantic import BaseModel, Field, field_validator


class RequestCategory(str, Enum):
    """Categories of service requests."""
    POTHOLE = "pothole"
    STREETLIGHT = "streetlight"
    SIGN_DAMAGE = "sign_damage"
    DEBRIS = "debris"
    GRAFFITI = "graffiti"
    TRAFFIC_SIGNAL = "traffic_signal"


class WeatherCondition(str, Enum):
    """Weather conditions."""
    CLEAR = "clear"
    RAIN = "rain"
    SNOW = "snow"
    SEVERE = "severe"


class Skill(str, Enum):
    """Crew skills."""
    ELECTRICAL = "electrical"
    ASPHALT = "asphalt"
    GENERAL_MAINTENANCE = "general_maintenance"
    SIGNAGE = "signage"
    TRAFFIC_CONTROL = "traffic_control"


class Equipment(str, Enum):
    """Equipment types."""
    TRUCK = "truck"
    ASPHALT_PATCHER = "asphalt_patcher"
    AERIAL_LIFT = "aerial_lift"
    PAINTING_EQUIPMENT = "painting_equipment"
    TRAFFIC_CONES = "traffic_cones"


class ServiceRequest(BaseModel):
    """Service request data model."""
    request_id: str
    category: RequestCategory
    latitude: float = Field(..., ge=-90, le=90)
    longitude: float = Field(..., ge=-180, le=180)
    time_reported: datetime
    neighborhood: str
    historical_escalation_rate: float = Field(..., ge=0, le=1)
    weather_conditions: WeatherCondition
    priority_score: Optional[float] = Field(None, ge=0, le=1)
    estimated_duration: Optional[float] = Field(None, gt=0)
    status: str = "pending"
    assigned_crew_id: Optional[str] = None
    actual_completion_time: Optional[datetime] = None
    escalation_event: bool = False
    escalation_time: Optional[datetime] = None

    @field_validator('priority_score', 'historical_escalation_rate')
    @classmethod
    def check_probability(cls, v: Optional[float]) -> Optional[float]:
        """Validate probability values are between 0 and 1."""
        if v is not None and (v < 0 or v > 1):
            raise ValueError('Probability must be between 0 and 1')
        return v

    class Config:
        use_enum_values = True


class Crew(BaseModel):
    """Crew data model."""
    crew_id: str
    current_location: tuple[float, float]
    skills: Set[Skill]
    equipment: Set[Equipment]
    shift_start: time
    shift_end: time
    assigned_requests: List[str] = Field(default_factory=list)
    total_distance_traveled: float = Field(default=0.0, ge=0)
    current_job: Optional[str] = None
    status: str = "available"

    class Config:
        use_enum_values = True


class DispatchPlan(BaseModel):
    """Dispatch plan for a crew."""
    crew_id: str
    route: List[ServiceRequest]
    estimated_completion_times: List[datetime]
    total_distance: float = Field(..., ge=0)
    total_duration: float = Field(..., ge=0)

    @field_validator('route', 'estimated_completion_times')
    @classmethod
    def check_lists_match(cls, v, info):
        """Ensure route and completion times have same length."""
        if 'route' in info.data and len(v) != len(info.data['route']):
            raise ValueError('Route and estimated_completion_times must have same length')
        return v


class SimulationResults(BaseModel):
    """Simulation results and metrics."""
    dispatcher_type: str
    simulation_date: datetime
    num_requests: int
    num_crews: int
    mean_completion_time: float
    median_completion_time: float
    high_priority_late_pct: float
    total_distance: float
    neighborhood_disparity: float
    completed_requests: int
    pending_requests: int
    completion_times: List[float] = Field(default_factory=list)

    class Config:
        arbitrary_types_allowed = True
