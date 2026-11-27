import sys
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# Assistance from ChatGPT was used to help with the creation of certain graphs, as well as for minor debugging errors in this code. 

#---------------------------------------------------------------------------------------------GRAPHS--------------------------------------------------------------------------------------------------

def plot_distance_to_mro(elapsed_minutes, rover_to_mro):

    plt.plot(elapsed_minutes, rover_to_mro, marker='o', markersize=2, linestyle='-', color="#7C3F0F", label='Rover to MRO Distance')

    plt.xlabel("Elapsed Time (minutes)")
    plt.ylabel("Distance (km)")
    plt.title("Distance between rover and elevation over time")
    plt.legend()
    plt.grid(True)

    #plt.show()

def plot_communication_visibility(data, visibility_type="rover"):

    satellite_names = [
        "MRO", "Alpha", "Bravo", "Charlie", "Delta",
        "Echo", "Foxtrot", "Golf", "Hotel", "India"
    ]

    active_satellites = []

    for name in satellite_names:

        column = f"{name}_{visibility_type}_visible"

        if column in data.columns:
            active_satellites.append(name)

    times = data["elapsed_minutes"].to_numpy() / 60
    step = np.median(np.diff(times))

    colors = {
        "MRO": "#E48639",
        "Alpha": "#19A5E6",
        "Bravo": "#31966C",
        "Charlie": "#9467BD",
        "Delta": "#9467BD",
        "Echo": "#D821AE",
        "Foxtrot": "#0E5D27",
        "Golf": "#CCB90F",
        "Hotel": "#32BAD9",
        "India": "#CB6565",
        "Combined": "#D0A13D"
    }

    def get_intervals(visibility):

        intervals = []
        start = None

        for i in range(len(visibility)):

            if visibility[i] and start is None:
                start = times[i]

            if start is not None:

                if not visibility[i]:
                    intervals.append((start, times[i] - start))
                    start = None

                elif i == len(visibility) - 1:
                    intervals.append((start, times[i] + step - start))
                    start = None

        return intervals

    combined_visibility = np.zeros(len(data), dtype=bool)

    fig, ax = plt.subplots(
        figsize=(12, 2 + len(active_satellites) * 0.7)
    )

    bar_height = 0.55

    for i, name in enumerate(active_satellites):

        column = f"{name}_{visibility_type}_visible"

        visibility = data[column].to_numpy(dtype=bool)

        combined_visibility |= visibility

        intervals = get_intervals(visibility)

        ax.broken_barh(
            intervals,
            (i, bar_height),
            facecolors=colors[name]
        )

    combined_intervals = get_intervals(combined_visibility)

    ax.broken_barh(
        combined_intervals,
        (len(active_satellites), bar_height),
        facecolors=colors["Combined"]
    )

    labels = active_satellites + ["Combined"]

    ax.set_yticks(
        np.arange(len(labels)) + bar_height / 2
    )

    ax.set_yticklabels(labels)

    ax.set_xlim(times[0], times[-1] + step)
    ax.set_ylim(-0.3, len(labels) + 0.3)

    ax.set_xlabel("Elapsed Time (hours)")

    if visibility_type == "rover":
        ax.set_title("Satellite Visibility from Rover")
    else:
        ax.set_title("Satellite Visibility to Earth")

    ax.grid(axis="x", linestyle="--", alpha=0.25)
    ax.set_axisbelow(True)
    ax.invert_yaxis()

    plt.tight_layout()
    plt.show()

def plot_data_buffers(time_history, rover_buffer_history, satellite_buffer_history):

    plt.figure(figsize=(12, 6))

    times = np.array(time_history) / 60

    # Plot the rover buffer
    plt.plot(
        times,
        rover_buffer_history,
        color="#E48639",
        linewidth=2,
        label="Rover Buffer"
    )

    # Plot each satellite's buffer
    for sat in satellite_buffer_history:

        plt.plot(
            times,
            satellite_buffer_history[sat],
            linewidth=1.5,
            label=f"{sat} Buffer"
        )

    plt.xlabel("Elapsed Time (hours)")
    plt.ylabel("Stored Data (MB)")
    plt.title("Rover and Satellite Buffer Accumulation")

    plt.legend(
        loc="upper left",
        bbox_to_anchor=(1.02, 1)
    )

    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    plt.savefig("data_buffer_accumulation.png", dpi=300)
    plt.show()

def plot_bundle_timeline(bundles):

    plt.figure(figsize=(12, 6))

    labels_added = set()

    for bundle in bundles:

        bundle_id = bundle["id"]
        created = bundle["created_at"]
        first_sent = bundle["first_transmission_at"]
        sat_received = bundle["received_by_sat_at"]
        first_downlink = bundle["first_downlink_at"]
        earth_sent = bundle["sent_to_earth_at"]
        earth_delivered = bundle["delivered_to_earth_at"]

        # Waiting at rover
        if first_sent is not None:

            label = "Waiting at Rover"

            plt.hlines(
                bundle_id, created, first_sent,
                color="#E7AD7E", linewidth=3,
                label=label if label not in labels_added else None
            )

            labels_added.add(label)

        # Rover to satellite upload
        if first_sent is not None and sat_received is not None:

            label = "Rover to Satellite"

            plt.hlines(
                bundle_id, first_sent, sat_received,
                color="#0394D8", linewidth=3,
                label=label if label not in labels_added else None
            )

            labels_added.add(label)

        # Waiting at satellite
        if sat_received is not None and first_downlink is not None:

            label = "Waiting at Satellite"

            plt.hlines(
                bundle_id, sat_received, first_downlink,
                color="#9467BD", linewidth=3,
                label=label if label not in labels_added else None
            )

            labels_added.add(label)

        # Satellite to Earth transmission
        if first_downlink is not None and earth_sent is not None:

            label = "Satellite to Earth Transmission"

            plt.hlines(
                bundle_id, first_downlink, earth_sent,
                color="#3DC98E", linewidth=3,
                label=label if label not in labels_added else None
            )

            labels_added.add(label)

        # Propagation delay
        if earth_sent is not None and earth_delivered is not None:

            label = "Propagation Delay"

            plt.hlines(
                bundle_id, earth_sent, earth_delivered,
                color="#9CA3AF", linewidth=3,
                label=label if label not in labels_added else None
            )

            labels_added.add(label)

        if earth_delivered is not None:

            label = "Delivered to Earth"

            plt.plot(
                earth_delivered, bundle_id, "o",
                color="#31966C", markersize=4,
                label=label if label not in labels_added else None
            )

            labels_added.add(label)

    plt.xlabel("Elapsed Time (minutes)")
    plt.ylabel("Bundle ID")
    plt.title("Individual Bundle Transmission Timeline")

    plt.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.12),
        ncol=3,
        frameon=False
    )

    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()

def plot_bundle_waiting_times(bundles):

    bundle_ids = []
    waiting_times = []

    for bundle in bundles:

        if bundle["first_transmission_at"] is not None:
            bundle_ids.append(bundle["id"])

            waiting_times.append(
                bundle["first_transmission_at"]
                - bundle["created_at"]
            )

    plt.figure(figsize=(11, 5))

    plt.bar(bundle_ids, waiting_times, color="#E48639")

    plt.xlabel("Bundle ID")
    plt.ylabel("Waiting Time (minutes)")
    plt.title("Rover Waiting Time by Bundle")
    plt.xticks(bundle_ids)
    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.show()

def plot_generated_vs_delivered(
    time_history, earth_data_history, bundles
):

    generated_data = []

    for time in time_history:

        total = sum(
            bundle["size_mb"]
            for bundle in bundles
            if bundle["created_at"] < time
        )

        generated_data.append(total)

    plt.figure(figsize=(12, 5))

    plt.step(
        np.array(time_history) / 60,
        generated_data,
        where="post",
        label="Data Generated",
        color="#E48639"
    )

    plt.step(
        np.array(time_history) / 60,
        earth_data_history,
        where="post",
        label="Data Delivered",
        color="#31966C"
    )

    plt.xlabel("Elapsed Time (hours)")
    plt.ylabel("Cumulative Data (MB)")
    plt.title("Data Generation vs. Data Delivery")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()

#-----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------


# This simulates a store and forward transfer model
def simulate_data_transfer(rover_to_sat_visibility, sat_to_earth_visibility, rover_communication_with_sat_times, elapsed_minutes, data):

    assert set(rover_to_sat_visibility) == set(sat_to_earth_visibility), ("Rover and Earth visibility dictionaries contain different satellites")

    DATA_MB = 12.0                                       # Data to be transfered
    ROVER_DATA_GENERATION_INTERVAL = 30                 # How often 5MB of data is generated
    ROVER_TO_MRO_RATE = 2.0                             # How much data can be transferred from the rover to mro per minute
    SAT_TO_EARTH_RATE = 1.0                             # How much data can be transferred from mro to earth every minute
    EARTH_PROPOGATION_DELAY = 12                        # The delay it takes to get data from a satellite to earth

    rover_data = 0                                      # How much data the rover has -- it needs to be stored until sat is available     
    earth_data = 0                                      # How much data has been received by earth
    transmitting_to_earth = 0                           # How much data is currently in the process of being transferred to earth
    rover_active_minutes = 0                             
    rover_waiting_for_visibility = 0                    
    rover_idle_with_visibility = 0                      

    sat_to_earth_bundle_dict = {}                       # Dict that stores which satellites are holding which bundles at all moments
    sat_data = {}                                       # Dict that stores how much data is being stored by each satellites 
    all_bundles = []                                    # List that stores all the bundles created
    rover_queue = []                                    # List that stores all the bundles lined up in the rover queue
    in_flight_to_earth = []                             # List that stores all the bundles in transport to earth
    rover_buffer_history = []                           # List that stores how much data is accumulating in the rover
    satellite_buffer_history = {}                       # Dict that stores how much data is accumulating in all the satellites
    earth_data_history = []                             # List that stores all data that successfully arrived to earth
    time_history = []                                   # List that stores the times data successfully arrived to earth

    for sat in sat_to_earth_visibility:                 # Initializes the sat_to_earth_bundle_dict to empty lists that will later store a list of the bundles
        sat_to_earth_bundle_dict[sat] = []

    for sat in rover_to_sat_visibility:                 # Initializes all the data stored per satellite in sat_data to zero 
        sat_data[sat] = 0
    
    for sat in rover_to_sat_visibility:                 # Initializes all the satellites in the satellite_to_buffer_dict to zero to later store the accumulated data values
        satellite_buffer_history[sat] = []



    for index in range(len(elapsed_minutes) - 1):               # Loops through every minute in the 24 hours

        time = float(elapsed_minutes[index])                    # Gets current time and sets the end time as a minute later
        end_time = float(elapsed_minutes[index + 1])
        assert np.isclose(end_time - time, 1.0)                            

        visible_satellites = []

        for sat in rover_to_sat_visibility:                     # Creates a list of all the satellites currently within visibility of the rover
            if rover_to_sat_visibility[sat][index]:
                visible_satellites.append(sat)

        if len(visible_satellites) > 1 and len(rover_queue) > 0:

            print(f"Minute {time}: " f"Multiple satellites visible: {visible_satellites}")
            print("Rover queue:", [(bundle["id"], bundle["assigned_satellite"]) for bundle in rover_queue])

        if time % ROVER_DATA_GENERATION_INTERVAL == 0:          # If 30 minutes have passed. 

            bundle = {"id": len(all_bundles)+1,                 # Creates a new bundle
                    "size_mb": DATA_MB,                                     
                    "created_at": time,                                 
                    "rover_remaining_mb": DATA_MB,                          
                    "sat_remaining_mb": 0.0,
                    "assigned_satellite": None,
                    "first_transmission_at": None,                          
                    "received_by_sat_at": None,                            
                    "first_downlink_at": None,
                    "sent_to_earth_at": None,                               
                    "delivered_to_earth_at": None                           
            }

            all_bundles.append(bundle)                                      # Add the bundle to all the bundles
            rover_queue.append(bundle)                                      # Add the bundle at the back of the rover queue
            rover_data += DATA_MB                                           # Increase the amount of data at the rover


        for satellite in sat_to_earth_bundle_dict:                          # Loops through all the satellites in the dict that stores their bundles

            if (len(sat_to_earth_bundle_dict[satellite]) > 0 and sat_to_earth_visibility[satellite][index]):    # If the satellite has bundles and currently has visibility to earth...

                bundle = sat_to_earth_bundle_dict[satellite][0]             # Set the bundle as the first bundle in the satellites list of bundles
                
                if bundle["first_downlink_at"] is None:                     # If this is the first time a satellite begins transmitting data to earth, record the time
                    bundle["first_downlink_at"] = time

                transfer_capacity = SAT_TO_EARTH_RATE
                amount = min(transfer_capacity, bundle["sat_remaining_mb"]) 
                
                bundle["sat_remaining_mb"] -= amount                        # Adjust the amount of data still in the bundle
                sat_data[satellite] -= amount                               # Adjust the amount of data in the satellites overall data
                transmitting_to_earth += amount                             # Adjust how much data is currently being transmitted to earth


                if (np.isclose(bundle["sat_remaining_mb"], 0)):             # Checks is MRO has finished sending an entire bundle of data to earth
                    
                    bundle["sat_remaining_mb"] = 0.0                        
                    bundle["sent_to_earth_at"] = end_time
                    arrival_time = (end_time + EARTH_PROPOGATION_DELAY)     # States the time the data got to earth
                    in_flight_to_earth.append((arrival_time, bundle))       # Adds to a queue that the data is currently heading to earth & is in the midde of the earth propogation delay
                    sat_to_earth_bundle_dict[satellite].pop(0)              # Remove the bundle of the list of bundles that satellite has to deal with

       
        # Contact aware bundle and satellite selection
        selected_bundle = None
        selected_sat = None

        resumable_bundles = []                                  # Bundles that are already assigned
        unassigned_bundles = []                                 # Bundles that need to be assigned

        for bundle in rover_queue:

            assigned_sat = bundle["assigned_satellite"]

            if assigned_sat is not None:                        

                if assigned_sat in visible_satellites:          # If the bundle is assigned and it's satellite is currently in view, add to bundles that need to resume transmission
                    resumable_bundles.append(bundle)
            else:
                unassigned_bundles.append(bundle)

        if len(resumable_bundles) > 0:                          # If there are satellites to be resumed, select that satellite and bundle

            selected_bundle = resumable_bundles[0]
            selected_sat = selected_bundle["assigned_satellite"]
        elif len(unassigned_bundles) > 0:                       # If there are new bundles to be transmitted, determine where to assign them

            bundle = unassigned_bundles[0]
            estimated_completion_times = {}                     # Stores the time that each satellite will finish receiving all the bundles data

            for sat in rover_to_sat_visibility:                 # Looks at every satellite, both in a communication window and not

                remaining_data = bundle["rover_remaining_mb"]

                for future_index in range(index, len(elapsed_minutes) - 1): # Loops through every minute from the current time until the end of the 24 hours

                    if rover_to_sat_visibility[sat][future_index]:          # Checks whether a satellite will be available at a given minute

                        remaining_data -= ROVER_TO_MRO_RATE

                        if remaining_data <= 0:                             # If the bundle will have finished transmitting, set the estimated completion time to the future index

                            estimated_completion_times[sat] = elapsed_minutes[future_index + 1]
                            break

            if len(estimated_completion_times) > 0:

                best_sat = min(estimated_completion_times, key=lambda sat: estimated_completion_times[sat]) # Selects the closest estimated completion time and sets as the best satellite

                if best_sat in visible_satellites:                          # Only assign when the chosen satellite is visible
                    
                    selected_sat = best_sat
                    selected_bundle = bundle
                    bundle["assigned_satellite"] = selected_sat
                    print(f"Minute {time}: Bundle {bundle['id']} " f"assigned to {selected_sat}. "f"Predicted upload completion: " f"{estimated_completion_times[selected_sat]}")

        if selected_bundle is not None:                                 # If the rover currently has bundle data it can send... 

            amount = min(ROVER_TO_MRO_RATE, selected_bundle["rover_remaining_mb"])

            if selected_bundle["first_transmission_at"] is None:        # If data has not yet been transmitted, set it as the start time
                selected_bundle["first_transmission_at"] = time

            selected_bundle["rover_remaining_mb"] -= amount             # Decrease the data in the bundle at the rover and increase the data in the bundle at the satellite
            selected_bundle["sat_remaining_mb"] += amount

            rover_data -= amount
            sat_data[selected_sat] += amount

            # Has the entire bundle reached the satellite?
            if np.isclose(selected_bundle["rover_remaining_mb"], 0):    # If the bundle has no data left to transfer... remove the bundle from the rover queue

                selected_bundle["rover_remaining_mb"] = 0.0
                selected_bundle["received_by_sat_at"] = end_time
                sat_to_earth_bundle_dict[selected_sat].append(selected_bundle)
                rover_queue.remove(selected_bundle)

      
        if selected_bundle is not None:                                 # If the rover has selected a bundle that can currently transmit data...
            rover_active_minutes += 1                                   # Increase the number of active transmission minutes
        elif len(rover_queue) > 0:                                      # If there is bundles in the rover...
            if (len(visible_satellites) == 0):                          # If there are no visible satellites...
                rover_waiting_for_visibility += 1                       # Increase the amount of time the rover is waiting to see a satellite
            else:
                rover_idle_with_visibility += 1                         # Increase the amount of time the rover sees a satellite and has data, but can't transfer it

            
        still_in_flight = []                                            # Keeps track of which packages are still in flight at that minute

        for arrival_time, bundle in in_flight_to_earth:
            if arrival_time <= end_time:
                bundle["delivered_to_earth_at"] = arrival_time
                earth_data += bundle["size_mb"]
                transmitting_to_earth -= bundle["size_mb"]
            else:
                still_in_flight.append((arrival_time, bundle))
                
        in_flight_to_earth = still_in_flight
        rover_buffer_history.append(rover_data)

        for sat in sat_data:
            satellite_buffer_history[sat].append(sat_data[sat])

        earth_data_history.append(earth_data)
        time_history.append(end_time)

        assert rover_data >= -1e-9
        assert transmitting_to_earth >= -1e-9

        for sat in sat_data:
            assert sat_data[sat] >= -1e-9
        
        total_generated_so_far = len(all_bundles) * DATA_MB
        total_accounted_for = (rover_data + sum(sat_data.values()) + earth_data + transmitting_to_earth)
        assert np.isclose(total_generated_so_far, total_accounted_for), f"Data conservation error at minute {time}"
                
        for bundle in all_bundles:

            remaining = (bundle["rover_remaining_mb"] + bundle["sat_remaining_mb"])
            assert remaining >= -1e-9
            assert remaining <= DATA_MB + 1e-9

            if bundle["delivered_to_earth_at"] is not None:
                assert np.isclose(remaining, 0.0)

    delivered_bundles = [bundle for bundle in all_bundles if bundle["delivered_to_earth_at"] is not None]

    print("\nDATA TRANSFER RESULTS")
    print("-------------------------------")
    print("Total bundles:", len(all_bundles))
    print("Delivered bundles:", len(delivered_bundles))
    print(f"Generated data: {total_generated_so_far:.1f} MB")
    print(f"Rover buffer: {rover_data:.1f} MB")
    print("Satellite Buffers:")

    for sat in sat_data:
        print(f" {sat}: {sat_data[sat]:.1f} MB")

    print(f"Earth received: {earth_data:.1f} MB")
    print(f"In flight: {transmitting_to_earth:.1f} MB")
    print("\nROVER SCHEDULING PERFORMANCE")
    print("--------------------------------")
    print("Rover active minutes:", rover_active_minutes)
    print("Rover waiting for satellite visibility:", rover_waiting_for_visibility)
    print("Rover idle minutes with satellite visibility:", rover_idle_with_visibility)

    total_minutes = len(elapsed_minutes) - 1

    print("Percentage of time actively uploading:", f"{100 * rover_active_minutes / total_minutes:.2f}%")
    print(f"Rover buffer: {rover_data:.1f} MB")
    print(f"Earth received: {earth_data:.1f} MB")
    print(f"In flight: {transmitting_to_earth:.1f} MB")
    print("\nSATELLITE UTILIZATION")
    print("--------------------------------")

    for sat in sat_data:

        assigned = [
            bundle for bundle in all_bundles
            if bundle["assigned_satellite"] == sat
        ]

        delivered = [
            bundle for bundle in assigned
            if bundle["delivered_to_earth_at"] is not None
        ]

        completed_uploads = [
            bundle for bundle in assigned
            if bundle["received_by_sat_at"] is not None
        ]

        print(f"\n{sat}:")
        print("Assigned bundles:", len(assigned))
        print("Completed uploads:", len(completed_uploads))
        print("Delivered bundles:", len(delivered))

    return (time_history, rover_buffer_history, satellite_buffer_history, earth_data_history, all_bundles)



def analyze_rover_coverage(rover_to_sat_visibility, elapsed_minutes):

    longest_gap = 0
    current_gap = 0
    total_visible_minutes = 0

    for index in range(len(elapsed_minutes) - 1):

        any_visible = False

        for sat in rover_to_sat_visibility:

            if rover_to_sat_visibility[sat][index]:
                any_visible = True
                break

        if any_visible:
            total_visible_minutes += 1
            longest_gap = max(longest_gap, current_gap)
            current_gap = 0
        else:
            current_gap += 1

    longest_gap = max(longest_gap, current_gap)

    total_minutes = len(elapsed_minutes) - 1

    print("\nROVER COVERAGE PERFORMANCE")
    print("--------------------------------")
    print("Total visible minutes:", total_visible_minutes)
    print("Combined visibility percentage:", f"{100 * total_visible_minutes / total_minutes:.2f}%")
    print("Longest no-contact gap:", longest_gap, "minutes")


def analyze_bundle_performance(bundles):

    waiting_times = []
    delivery_times = []
    delivered_count = 0

    for bundle in bundles:

        # Time waiting at the rover before upload begins
        if bundle["first_transmission_at"] is not None:

            waiting_time = (bundle["first_transmission_at"] - bundle["created_at"])
            waiting_times.append(waiting_time)

        # End-to-end delivery time
        if bundle["delivered_to_earth_at"] is not None:

            delivery_time = (bundle["delivered_to_earth_at"] - bundle["created_at"])
            delivery_times.append(delivery_time)
            delivered_count += 1

    total_bundles = len(bundles)

    delivery_ratio = (delivered_count / total_bundles * 100 if total_bundles > 0 else 0)

    print("\nNETWORK PERFORMANCE")
    print("-------------------------------")
    print(f"Generated bundles: {total_bundles}")
    print(f"Delivered bundles: {delivered_count}")
    print(f"Delivery ratio: {delivery_ratio:.2f}%")

    if waiting_times:
        print(f"Average rover waiting time: " f"{np.mean(waiting_times):.2f} minutes")

    if delivery_times:
        print(f"Average end-to-end delivery time: "f"{np.mean(delivery_times):.2f} minutes")
    else:
        print("No bundles delivered within the simulation.")

    return waiting_times, delivery_times



def read_visibility_column(series):
    values = (series.astype(str).str.strip().str.lower().map({"true": True, "false": False}))

    if values.isna().any():
        raise ValueError(f"Invalid visibility values in {series.name}")

    return values.to_numpy(dtype=bool)



def main():
    
    mro_visibility_excel_file = sys.argv[1]      # Gets file
    data = pd.read_csv(mro_visibility_excel_file)

    all_sat_rover_visibility_dict = {}
    all_sat_earth_visibility_dict = {} 

    all_rover_satellite_communication_dict = {}

    for satellite in data.columns:

        if satellite.endswith("_rover_visible"):
            name = satellite.removesuffix("_rover_visible")
            all_sat_rover_visibility_dict[name] = (read_visibility_column(data[satellite]))

        elif satellite.endswith("_earth_visible"):
            name = satellite.removesuffix("_earth_visible")
            all_sat_earth_visibility_dict[name] = (read_visibility_column(data[satellite]))

    for satellite in all_sat_rover_visibility_dict:
        
        all_rover_satellite_communication_dict[satellite] = []
        minute = 0

        for visibility in all_sat_rover_visibility_dict[satellite]: 
            if visibility == True:
                all_rover_satellite_communication_dict[satellite].append(minute) 

            minute += 1

    print(all_rover_satellite_communication_dict)

    elapsed_minutes = data["elapsed_minutes"].to_numpy()

    analyze_rover_coverage(all_sat_rover_visibility_dict, elapsed_minutes)

    plot_communication_visibility(data, "rover")
    plot_communication_visibility(data, "earth")

    time_history, rover_buffer_history, satellite_buffer_history, earth_data_history, bundles = simulate_data_transfer(all_sat_rover_visibility_dict, all_sat_earth_visibility_dict, all_rover_satellite_communication_dict, elapsed_minutes, data)

    analyze_bundle_performance(bundles)
    plot_data_buffers(time_history, rover_buffer_history, satellite_buffer_history)    
    plot_bundle_timeline(bundles)
    plot_bundle_waiting_times(bundles)
    plot_generated_vs_delivered(time_history, earth_data_history, bundles)

if __name__ == '__main__':
    main()