
from pathlib import Path
import spiceypy as spice
import numpy as np
import pandas as pd


# Assistance from ChatGPT was used to find the relevant files to perform these calculations
# ChatGPT also provided assistance on learning and understanding how to use the SPICE files to find trajectory and rotation of MRO and Mars

MAX_SATELLITES = 10
NUMBER_OF_SATELLITES = 2
ORBITAL_PERIOD = 112 * 60                           # MRO period in seconds -- assumes the orbital period is 112 minutes

BASE_DIR = Path(__file__).resolve().parent
KERNEL_DIR = BASE_DIR / "SPICE_Kernel_Files"
OUTPUT_DIR = BASE_DIR 
OUTPUT_DIR.mkdir(exist_ok=True)

SATELLITE_NAMES = ["MRO", "Alpha", "Bravo", "Charlie", "Delta", "Echo", "Foxtrot", "Golf", "Hotel", "India"]

# Here we can set what orbital plane we want each satellite to be orbiting on
SATELLITE_PLANE_ANGLES = {"MRO": 0, "Alpha": 0, "Bravo": 0, "Charlie": 0, "Delta": 0,
                          "Echo": 90, "Foxtrot": 90, "Golf": 90, "Hotel": 90, "India": 90}

# These determine where the satellites should be placed on the orbital plane
SATELLITE_PHASES = {
    "MRO": 0.0,
    "Alpha": 0.2,
    "Bravo": 0.4,
    "Charlie": 0.6,
    "Delta": 0.8,
    "Echo": 0.0,
    "Foxtrot": 0.2,
    "Golf": 0.4,
    "Hotel": 0.6,
    "India": 0.8
}

# Sets the number of satellites total to orbit
ACTIVE_SATELLITES = SATELLITE_NAMES[:NUMBER_OF_SATELLITES]

# Set 0.0 for original plane and 90.0 for independent rotated-plane experiment.
PLANE_CONFIGURATION = "two_planes_0_90"


# Simulates satellites orbiting Mars on different orbital planes
# axis = direction to rotate around, degrees = how many degrees to rotate
# Assistance from AI was used to figure out Rodrigues rotation formula
def axis_angle_rotation(axis, degrees):

    axis = np.asarray(axis, dtype=float)                            
    axis = axis / np.linalg.norm(axis)
    x, y, z = axis                                              # gets axis components
    K = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])          # constructs a k matrix, which calculates the cross product between the rotation axis and another vector
    angle = np.radians(degrees)
    return (np.eye(3) * np.cos(angle) + (1 - np.cos(angle)) * np.outer(axis, axis) + np.sin(angle) * K)     # Formula that produces a rotation that perserves distance and angles


phase_fractions = np.arange(MAX_SATELLITES)/MAX_SATELLITES

# Loads the NASA SPICE kernels
SPICE_Kernel_Files = [
    "naif0012.tls",
    "pck00008.tpc",
    "mro_v17.tf",
    "de440s.bsp",
    "mar097.bsp",
    "mro_psp42.bsp",
    "mro_psp42_ssd_mro95a.bsp"
]

for kernel in SPICE_Kernel_Files:
    path = KERNEL_DIR / kernel

    if not path.exists():
        raise FileNotFoundError(f"Missing kernel: {path}")

    spice.furnsh(str(path))                                                         #furnsh() loads the file into SPICE
    print(f"Loaded: {kernel}")


# Want to find out whether the line between MRO and Earth intersects mars
# Returns true if the line segment from MRO to Earth's center intersects the Mars reference ellipsoid.
def mars_blocks_earth(mro_position, earth_position, mars_radii):

    a, b, c = mars_radii
    direction = earth_position - mro_position                                       # Gives displacement from MRO to earths center

    # Scale the coordinates so Mars becomes a  sphere
    origin_scaled = mro_position / np.array([a, b, c])
    direction_scaled = direction / np.array([a, b, c])

    # Solves the ray/ellipsoid intersection equation to know whether any point between MRO and Earth touches Mars
    # A negative discriminant = no intersection, zero = tangent to surface, positive = an intersection
    # Tells us if there is a mathematical line that intersects mars, but doesn't necessarily tell us whether there is a straight line between MRO and earth, but it's in front of mars and not through it
    A = np.dot(direction_scaled, direction_scaled)
    B = 2 * np.dot(origin_scaled, direction_scaled)
    C = np.dot(origin_scaled, origin_scaled) - 1

    discriminant = B**2 - 4*A*C

    if discriminant < 0:    
        return False

    # If there is an intersection, calculate the intersection points
    # If the line touches mars, t1 and t2 are equal, and therefore the line intersects mars
    sqrt_disc = np.sqrt(discriminant)
    t1 = (-B - sqrt_disc) / (2*A)
    t2 = (-B + sqrt_disc) / (2*A)

    return (0 <= t1 <= 1) or (0 <= t2 <= 1)

try:
    # Select a date within the January 1st - April 1st, 2017, MRO trajectory
    # Gets SPICE to calculate MROs position every 60 seconds over 24 hours
    # Will analyze the trajectory in a 24 hour period on January 2nd, 2017 -- UTC time = coordinated universal time (basis for time in all time zones)
    
    START_UTC = "2017-01-02 00:00:00"
    DURATION = 24
    SECONDS = 60

    # Take spacecraft position data and calculate when MRO is visible from a fixed rover location on mars
    # Calculate the satellites angle relative to the rover, and, for this project, assume that a negative angle means the rover is below the horizon -- above 0 degrees = communication opportunity
    # Doesn't account for antenna limitations, signal strength, terrain, or actual communication schedules, as that's not the focus of the project
    # Placing the fixed rover location near the equator

    ROVER_LATITUDE = 0.0
    ROVER_LONGITUDE = 0.0
    ROVER_ALTITUDE = 0.0

    # Starts simulation time
    # str2et() converts UTC date string into the numerical value SPICE expects 
    # SPICE doesn't use ordinary date strings, but instead uses a time representation called ephemeris time (ET)
    
    start_et = spice.str2et(START_UTC)

    # Freeze the rotation axis in an inertial frame so the synthetic plane does not rotate with Mars's surface.
    mars_pole_j2000 = spice.pxform("IAU_MARS", "J2000", start_et) @ np.array([0., 0., 1.])
    plane_rotations = {angle: axis_angle_rotation(mars_pole_j2000, angle)
                       for angle in set(SATELLITE_PLANE_ANGLES.values())}


    # Calculate the location of MRO relative to the fixed rover position to determine if it's visible 
    mars_xyz_radius = spice.bodvrd("MARS", "RADII", 3)[1]                               # Retrieves x, y, z coordinates -- gives the planets ellipsoid dimentions in km's
    mars_x_radius = mars_xyz_radius[0]
    mars_y_radius = mars_xyz_radius[1]
    mars_z_radius = mars_xyz_radius[2]

    flattening_pole = (mars_x_radius - mars_z_radius) / mars_x_radius                   # Accounts for the slightly flattened poles mars has, in order to accurately get where the station is located in 3D space and it's horizon line

    latitude = np.radians(ROVER_LATITUDE)                                               # Converts location into North-South
    longitude = np.radians(ROVER_LONGITUDE)                                             # Converts location into East-West

    fixed_rover = spice.georec(longitude, latitude, ROVER_ALTITUDE, mars_x_radius, flattening_pole)    # Converts the rovers locating into 3D coordinates

    # Surface normal = the point perpendicular to the fixed rover
    # Need this as we want to calculate whether MRO is above or below the visible horizon
    # This will tell us when a communication link is available

    surface_normal = spice.surfnm(mars_x_radius, mars_y_radius, mars_z_radius, fixed_rover)
    surface_normal /= np.linalg.norm(surface_normal) 

    # Calculate when there is visibility 
    results = []

    total_seconds = DURATION * (60*60)                                                  # Total seconds of the whole simulation --> hours of simulation * (seconds in a minute * minutes per hour)

    results = []
    visibility_mismatches = 0

    # This loop will go through 1441 individual moments (1441 = number of minutes in 24 hours)
    for seconds in range(0, total_seconds+1, SECONDS):

        et = start_et + seconds
        mro_position, _ = spice.spkpos("-74", et, "IAU_MARS", "NONE", "MARS")           #IAU Mars is a reference frame that rotates with Mars, allowing the rover to orbit with Mars
        rotation = spice.pxform("J2000", "IAU_MARS", et)
        satellite_positions = {}

        for satellite_name in ACTIVE_SATELLITES:
            phase_fraction = SATELLITE_PHASES[satellite_name]                           # Retrieves the fixed orbital phase for each satellite
            time_offset = phase_fraction * ORBITAL_PERIOD                               # Converts the orbital phase into a time difference between satellites
            future_position, _ = spice.spkpos("-74", et + time_offset, "J2000", "NONE", "MARS")
            plane_angle = SATELLITE_PLANE_ANGLES[satellite_name]
            satellite_position = rotation @ (plane_rotations[plane_angle] @ future_position)
            satellite_positions[satellite_name] = satellite_position
            

        earth_position, _ = spice.spkpos("EARTH", et, "IAU_MARS", "NONE", "MARS")
        rover_to_mro = mro_position - fixed_rover                                       # Lets us find the direction of the rover relative to MRO
        mro_to_earth = earth_position - mro_position                                    # Lets us find the direction of MRO relative to Earth
        earth_direction = (mro_to_earth/np.linalg.norm(mro_to_earth))                   # Determine if Mars is blocking MROs line to sight to earth
        mars_blocking = mars_blocks_earth(mro_position, earth_position, mars_xyz_radius)
        mro_to_earth_visible = not mars_blocking
        occultation_code = spice.occult("EARTH", "POINT", "IAU_MARS", "MARS", "ELLIPSOID", "IAU_MARS", "NONE", "-74", et)

        # Negative means Earth is occulted by Mars.
        # Zero means no occultation.
        # Positive means Mars is occulted by Earth.
        mro_to_earth_visible_spice = occultation_code >= 0

        if mro_to_earth_visible != mro_to_earth_visible_spice:
            print( f"Visibility mismatch at " f"{spice.et2utc(et, 'ISOC', 0)}")

        distance_to_mro = np.linalg.norm(rover_to_mro)                                  # Gives the straight line distance between the rover and MRO in km's

        # Store each satellite's elevation and visibility
        satellite_elevations = {}
        satellite_visibility = {}
        satellite_earth_visibility = {}

        # Calculate visibility for every satellite
        for satellite_name, satellite_position in satellite_positions.items():

            # Direction from rover to satellite
            direction = satellite_position - fixed_rover
            distance = np.linalg.norm(direction)
            direction = direction / distance

            # Calculate elevation
            sine_elevation = np.dot(direction, surface_normal)
            elevation = np.degrees(np.arcsin(np.clip(sine_elevation, -1.0, 1.0)))

            # Rover can see satellite if above horizon
            visible = elevation > 0.0

            # Determine whether Mars blocks the satellite's view of Earth
            earth_visible = not mars_blocks_earth(satellite_position, earth_position, mars_xyz_radius)
            satellite_elevations[satellite_name] = elevation
            satellite_visibility[satellite_name] = visible
            satellite_earth_visibility[satellite_name] = earth_visible

        # Calculate whether at least one satellite is visible
        combined_visibility = any(satellite_visibility.values())

        # Create one CSV row for this minute
        row = {"utc": spice.et2utc(et, "ISOC", 0), "elapsed_minutes": seconds / 60, "combined_visibility": combined_visibility}

        satellite_names = ["MRO", "Alpha", "Bravo", "Charlie", "Delta", "Echo", "Foxtrot", "Golf", "Hotel", "India"]

        # Add each satellite's results to the CSV
        for satellite_name in ACTIVE_SATELLITES:

            row[f"{satellite_name}_elevation"] = satellite_elevations[satellite_name]
            row[f"{satellite_name}_rover_visible"] = satellite_visibility[satellite_name]
            row[f"{satellite_name}_earth_visible"] = satellite_earth_visibility[satellite_name]

        results.append(row)


    # Save results
    print("\nVisibility Verification Results:")
    print(f"Total visibility mismatches: {visibility_mismatches}")

    radius, lon, lat = spice.reclat(fixed_rover)

    print("Rover latitude:", np.degrees(lat))
    print("Rover longitude:", np.degrees(lon))
    print("Rover distance from Mars center:", radius)

    data = pd.DataFrame(results)
    output_file = (OUTPUT_DIR / f"rover_visibility_to_sat_{NUMBER_OF_SATELLITES}_{PLANE_CONFIGURATION}.csv")
    data.to_csv(output_file, index = False)

    print(f"\nORBITAL PLANE CONFIGURATION: {PLANE_CONFIGURATION}")
    print("\nSATELLITE VISIBILITY RESULTS")
    print("--------------------------------")

    satellite_names = ["MRO", "Alpha", "Bravo", "Charlie", "Delta", "Echo", "Foxtrot", "Golf", "Hotel", "India"]

    for name in ACTIVE_SATELLITES:
        
        visible_samples = data[f"{name}_rover_visible"].sum()
        visibility_percentage = (data[f"{name}_rover_visible"].mean() * 100)

        print(f"\n{name}:")
        print(f"Visible samples: {visible_samples}")
        print(f"Visibility percentage: {visibility_percentage:.2f}%")


    print("\nACTIVE SATELLITE CONFIGURATION")
    print("--------------------------------")

    for satellite_name in ACTIVE_SATELLITES:

        phase = SATELLITE_PHASES[satellite_name]
        offset_minutes = phase * ORBITAL_PERIOD / 60
        print(f"{satellite_name}: " f"Plane angle = {SATELLITE_PLANE_ANGLES[satellite_name]} degrees, " f"Phase = {phase:.2f}, " f"Offset = {offset_minutes:.1f} minutes")


    print("\nCOMBINED NETWORK VISIBILITY")
    print("--------------------------------")
    print(f"Visible samples: {data['combined_visibility'].sum()}")
    print(f"Combined visibility percentage: " f"{data['combined_visibility'].mean() * 100:.2f}%")

finally:
    spice.kclear()



