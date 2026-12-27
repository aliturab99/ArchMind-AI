from enum import Enum
from typing import Literal, Optional
from pydantic import BaseModel, Field, model_validator


class RoomType(str, Enum):
    BEDROOM = "bedroom"
    BATH = "bath"
    BATHROOM = "bathroom"
    KITCHEN = "kitchen"
    LIVING = "living"
    LIVING_ROOM = "living_room"
    DRAWING_ROOM = "drawing_room"  # Separates formal guest room from TV lounge
    DINING = "dining"
    GARAGE = "garage"
    BALCONY = "balcony"
    STUDY = "study"
    LAUNDRY = "laundry"
    STORE = "store"
    STAIRCASE = "staircase"
    ENTRANCE = "entrance"


class KitchenStyle(str, Enum):
    OPEN = "open"
    CLOSED = "closed"
    SEMI_OPEN = "semi_open"


class Direction(str, Enum):
    NORTH = "north"
    SOUTH = "south"
    EAST = "east"
    WEST = "west"


class PlotSide(str, Enum):
    FRONT = "front"
    REAR = "rear"
    LEFT = "left"
    RIGHT = "right"


class RoomRequirement(BaseModel):
    id: str = Field(default="", description="Unique identifier for this individual room.")
    room_type: RoomType = Field(..., description="Standardized type of the room.")
    count: int = Field(default=1, ge=1, description="Number of rooms of this exact configuration.")
    floor: Optional[int] = Field(
        default=None,
        ge=1,
        le=5,
        description="Floor number (1 = ground floor, 2 = first/upstairs floor), if specified."
    )
    is_master: bool = Field(default=False, description="True if specified as master or primary.")
    attached_bath: bool = Field(default=False, description="True if the room requires an en-suite bathroom.")
    attached_to: Optional[str] = Field(default=None, description="Bedroom associated with an attached bath.")
    min_area_sqft: Optional[float] = Field(default=None, description="Minimum requested area in square feet.")
    width_ft: Optional[float] = Field(default=None, description="Requested width in feet, if specified.")
    length_ft: Optional[float] = Field(default=None, description="Requested length in feet, if specified.")
    notes: Optional[str] = Field(default=None, description="Specific details like 'walk-in closet', 'dirty kitchen', or '2-car capacity'.")


class SpatialConstraint(BaseModel):
    room_a: str = Field(..., description="ID of the primary room in the relationship.")
    relation: Literal["adjacent_to", "far_from", "connected_to", "open_to", "facing", "located_at"] = Field(
        ...,
        description="Spatial relationship type."
    )
    room_b: Optional[str] = Field(default=None, description="ID of the secondary room, if comparing two rooms.")
    target_direction: Optional[Direction] = Field(default=None, description="Compass direction if specified.")
    plot_side: Optional[PlotSide] = Field(default=None, description="Plot-relative side (front, rear, left, right) if compass direction is not used.")

    @model_validator(mode="after")
    def require_at_least_one_target(self):
        if self.room_b is None and self.target_direction is None and self.plot_side is None:
            raise ValueError("SpatialConstraint must specify room_b, target_direction, or plot_side.")
        return self


class PlotSetback(BaseModel):
    side: PlotSide = Field(..., description="Side of the plot where open space/setback is required.")
    depth_ft: Optional[float] = Field(default=None, description="Setback depth in feet, if specified.")
    purpose: Optional[str] = Field(default=None, description="e.g., 'ventilation and laundry', 'front lawn'.")


class PlotPoint(BaseModel):
    x_ft: float = Field(..., allow_inf_nan=False, description="Horizontal plot coordinate in feet, measured from the front-left corner.")
    y_ft: float = Field(..., allow_inf_nan=False, description="Depth coordinate in feet, measured inward from the front edge.")


PlotEdgeDirection = Literal["front", "inward", "back", "outward"]


class TrapezoidPlotDimensions(BaseModel):
    front_width_ft: float = Field(
        ..., gt=0, allow_inf_nan=False, description="Width of the front/street edge in feet."
    )
    rear_width_ft: float = Field(
        ..., gt=0, allow_inf_nan=False, description="Width of the edge opposite the front in feet."
    )
    left_side_ft: float = Field(
        ..., gt=0, allow_inf_nan=False, description="Length of the left boundary from the front."
    )
    right_side_ft: float = Field(
        ..., gt=0, allow_inf_nan=False, description="Length of the right boundary from the front."
    )


class FloorPlanRequirements(BaseModel):
    # Plot & Overall Structure
    plot_area_sqft: Optional[float] = Field(default=None, description="Total plot area in sq ft (e.g., width * length).")
    covered_area_per_floor_sqft: Optional[float] = Field(
        default=None,
        description="Maximum or target built-up area per floor in sq ft, if distinct from plot area."
    )
    plot_width_ft: Optional[float] = Field(default=None, description="Frontage or width of the plot in feet.")
    plot_length_ft: Optional[float] = Field(default=None, description="Depth or length of the plot in feet.")
    plot_outline_ft: Optional[list[PlotPoint]] = Field(
        default=None,
        description=(
            "Ordered boundary corners in feet, starting at the front-left corner; the first two "
            "points form the front/street edge, x runs along the frontage, and y runs inward. "
            "For irregular plots, provide this or enough ordered side measurements to derive it; "
            "do not replace the true boundary with a bounding rectangle."
        ),
    )
    plot_shape: Optional[Literal["rectangle", "irregular"]] = Field(
        default=None,
        description="Use irregular for any non-rectangular plot.",
    )
    plot_shape_description: Optional[str] = Field(
        default=None,
        description="The user's shape/topology name, such as U-shaped, L-shaped, or trapezoid.",
    )
    plot_side_lengths_ft: Optional[list[float]] = Field(
        default=None,
        description=(
            "All positive orthogonal-boundary side lengths in perimeter order, starting with "
            "the front/street edge. Convert each value to feet."
        ),
    )
    plot_edge_directions: Optional[list[PlotEdgeDirection]] = Field(
        default=None,
        description=(
            "For plot_side_lengths_ft, provide one local direction per side in the same order. "
            "The first must be front; front=+x along frontage, inward=+y, back=-x, outward=-y. "
            "This defines any orthogonal polygon without shape-specific assumptions."
        ),
    )
    plot_trapezoid_ft: Optional[TrapezoidPlotDimensions] = Field(
        default=None,
        description=(
            "For a trapezoid, capture front and rear parallel widths and left/right side lengths "
            "in feet. The front edge is the street side."
        ),
    )
    floors: int = Field(default=1, ge=1, le=5, description="Number of stories/floors requested.")
    entrance_facing: Optional[Direction] = Field(default=None, description="Direction the main entrance faces.")

    # Room Specifications
    rooms: list[RoomRequirement] = Field(default_factory=list, description="List of all requested rooms and their quantities.")
    defaults_added: list[str] = Field(default_factory=list, description="IDs of rooms added automatically and not requested by the user.")
    assumptions: list[str] = Field(default_factory=list, description="Deterministic assumptions made when requirements were incomplete.")
    kitchen_style: Optional[KitchenStyle] = Field(default=None, description="Preferred primary kitchen layout.")

    # Layout Rules, Setbacks & Exclusions
    constraints: list[SpatialConstraint] = Field(default_factory=list, description="Adjacency, privacy, or directional rules.")
    setbacks: list[PlotSetback] = Field(default_factory=list, description="Required open setbacks or yards along plot edges.")
    exclusions: list[str] = Field(default_factory=list, description="Explicitly unwanted features or rooms (e.g., 'no basement', 'no bathtubs').")
    architectural_style: Optional[str] = Field(default=None, description="e.g., 'modern', 'minimalist', 'open-concept'.")
    budget_tier: Optional[Literal["economy", "standard", "luxury"]] = Field(default=None, description="Budget category.")
    plan_result: Optional[dict] = None

    # Handling Ambiguity in Chat
    missing_critical_info: list[str] = Field(
        default_factory=list,
        description="Essential details not mentioned or conflicting in the user message."
    )

    @model_validator(mode="after")
    def clean_incomplete_constraints(self):
        """Silently drop any constraint where the LLM left all targets empty instead of crashing."""
        self.constraints = [
            c for c in self.constraints
            if
            c.room_b is not None or c.target_direction is not None or c.plot_side is not None
        ]
        return self