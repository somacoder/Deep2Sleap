#!/usr/bin/env python
"""
SLEAP Tracking Script for Hand-Corrected Instances
This script works around the tracking_score bug in SLEAP 1.4.1
"""

import sleap
import numpy as np
from typing import List, Optional
import os

def assign_tracks_to_instances(labels_path: str, output_path: str, 
                               num_animals: int = 2,
                               similarity_method: str = "centroid"):
    """
    Assign tracks to hand-corrected instances in SLEAP project.
    
    Args:
        labels_path: Path to input SLEAP project
        output_path: Path to save tracked output
        num_animals: Number of animals expected in the video
        similarity_method: Method for matching ("centroid", "iou", or "instance")
    """
    
    print(f"Loading labels from: {labels_path}")
    labels = sleap.load_file(labels_path)
    
    # First, let's check what we have
    print(f"Total labeled frames: {len(labels.labeled_frames)}")
    print(f"Total videos: {len(labels.videos)}")
    print(f"Existing tracks: {len(labels.tracks)}")
    
    # Count instances without tracks
    untracked_count = 0
    for lf in labels.labeled_frames:
        for inst in lf.instances:
            if inst.track is None:
                untracked_count += 1
    print(f"Instances without tracks: {untracked_count}")
    
    if untracked_count == 0:
        print("All instances already have tracks assigned!")
        labels.save(output_path)
        return
    
    # Method 1: Try using the SimpleTracker directly
    try:
        print("\nAttempting tracking with SimpleTracker...")
        
        # Import the tracker components
        from sleap.nn.tracking import Tracker
        
        # Create a simple tracker without the problematic parameters
        tracker = Tracker.from_config({
            'tracker': 'simple',
            'similarity': similarity_method,
            'match': 'greedy',
            'track_window': 5,
            'min_new_track_points': 1,
            'min_match_points': 1,
            'target_instance_count': num_animals,
            'post_connect_single_breaks': True
        })
        
        # Track each frame
        tracked_frames = []
        for i, lf in enumerate(labels.labeled_frames):
            if i % 10 == 0:
                print(f"  Processing frame {i+1}/{len(labels.labeled_frames)}...")
            
            if lf.instances:
                # Get the video frame
                img = labels.videos[lf.video].get_frame(lf.frame_idx)
                
                # Track instances
                tracked_instances = tracker.track(lf.instances, img=img)
                lf.instances = tracked_instances
            
            tracked_frames.append(lf)
        
        # Update labels with tracked frames
        labels.labeled_frames = tracked_frames
        
        # Update tracks list
        if hasattr(tracker, 'spawned_tracks'):
            labels.tracks = tracker.spawned_tracks
        
        print("Tracking completed successfully!")
        
    except Exception as e:
        print(f"SimpleTracker failed with error: {e}")
        print("\nFalling back to manual track assignment...")
        
        # Method 2: Manual track assignment based on proximity
        assign_tracks_manually(labels, num_animals)
    
    # Save the result
    print(f"\nSaving tracked labels to: {output_path}")
    labels.save(output_path)
    
    # Print statistics
    print_track_statistics(labels)


def assign_tracks_manually(labels, num_animals: int):
    """
    Manually assign tracks based on spatial proximity between frames.
    """
    from sleap import Track
    import numpy as np
    
    print("Performing manual track assignment...")
    
    # Create tracks if they don't exist
    while len(labels.tracks) < num_animals:
        track = Track(name=f"Track_{len(labels.tracks)}")
        labels.tracks.append(track)
    
    # Sort frames by video and frame index
    frames_by_video = {}
    for lf in labels.labeled_frames:
        if lf.video not in frames_by_video:
            frames_by_video[lf.video] = []
        frames_by_video[lf.video].append(lf)
    
    # Process each video
    for video, frames in frames_by_video.items():
        frames.sort(key=lambda x: x.frame_idx)
        
        # Track assignment for first frame
        if frames and frames[0].instances:
            for i, inst in enumerate(frames[0].instances[:num_animals]):
                if i < len(labels.tracks):
                    inst.track = labels.tracks[i]
        
        # Assign tracks based on proximity for subsequent frames
        for i in range(1, len(frames)):
            prev_frame = frames[i-1]
            curr_frame = frames[i]
            
            if not curr_frame.instances:
                continue
            
            # Get positions from previous frame
            prev_positions = {}
            for inst in prev_frame.instances:
                if inst.track is not None:
                    # Calculate centroid
                    points = inst.points_array
                    valid_points = points[~np.isnan(points).any(axis=1)]
                    if len(valid_points) > 0:
                        centroid = np.mean(valid_points, axis=0)
                        prev_positions[inst.track] = centroid
            
            # Assign current frame instances to nearest tracks
            unassigned_instances = [inst for inst in curr_frame.instances if inst.track is None]
            unassigned_tracks = [track for track in labels.tracks if track in prev_positions]
            
            # Match instances to tracks based on distance
            for inst in unassigned_instances:
                if not unassigned_tracks:
                    break
                
                # Calculate instance centroid
                points = inst.points_array
                valid_points = points[~np.isnan(points).any(axis=1)]
                if len(valid_points) == 0:
                    continue
                    
                inst_centroid = np.mean(valid_points, axis=0)
                
                # Find nearest track
                min_dist = float('inf')
                best_track = None
                for track in unassigned_tracks:
                    dist = np.linalg.norm(inst_centroid - prev_positions[track])
                    if dist < min_dist:
                        min_dist = dist
                        best_track = track
                
                if best_track is not None:
                    inst.track = best_track
                    unassigned_tracks.remove(best_track)
    
    print("Manual track assignment completed!")


def print_track_statistics(labels):
    """Print statistics about the tracked data."""
    track_counts = {}
    untracked = 0
    
    for lf in labels.labeled_frames:
        for inst in lf.instances:
            if inst.track is not None:
                track_id = labels.tracks.index(inst.track)
                if track_id not in track_counts:
                    track_counts[track_id] = 0
                track_counts[track_id] += 1
            else:
                untracked += 1
    
    print("\n=== Track Statistics ===")
    for track_id, count in sorted(track_counts.items()):
        track_name = labels.tracks[track_id].name if track_id < len(labels.tracks) else f"Track {track_id}"
        print(f"  {track_name}: {count} instances")
    
    if untracked > 0:
        print(f"  Untracked instances: {untracked}")
    
    print(f"Total tracks: {len(track_counts)}")
    print(f"Total tracked instances: {sum(track_counts.values())}")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Assign tracks to hand-corrected instances in a SLEAP project."
    )
    parser.add_argument("input_path", help="Input SLEAP project (.slp)")
    parser.add_argument("output_path", help="Where to save the tracked project (.slp)")
    parser.add_argument("--num-animals", type=int, default=1,
                        help="Number of animals in the video (default: 1)")
    parser.add_argument("--similarity", choices=["centroid", "iou", "instance"],
                        default="centroid", help="Matching method (default: centroid)")
    args = parser.parse_args()

    assign_tracks_to_instances(
        labels_path=args.input_path,
        output_path=args.output_path,
        num_animals=args.num_animals,
        similarity_method=args.similarity,
    )

    print("\n✅ Tracking complete! You can now export to CSV.")
