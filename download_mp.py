cat << 'EOF' > /storage/brno2/home/miapp/soundspaces/sound-spaces/download_mp.py
#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import argparse
import collections
import os
import tempfile
import urllib.request, urllib.parse, urllib.error

BASE_URL = 'http://kaldir.vc.cit.tum.de/matterport/'
RELEASE = 'v1/scans'
RELEASE_TASKS = 'v1/tasks/'
RELEASE_SIZE = '1.3TB'
TOS_URL = BASE_URL + 'MP_TOS.pdf'
FILETYPES = [
    'cameras',
    'matterport_camera_intrinsics',
    'matterport_camera_poses',
    'matterport_color_images',
    'matterport_depth_images',
    'matterport_hdr_images',
    'matterport_mesh',
    'matterport_skybox_images',
    'undistorted_camera_parameters',
    'undistorted_color_images',
    'undistorted_depth_images',
    'undistorted_normal_images',
    'house_segmentations',
    'region_segmentations',
    'image_overlap_data',
    'poisson_meshes',
    'sens'
]
TASK_FILES = {
    'keypoint_matching_data': ['keypoint_matching/data.zip'],
    'keypoint_matching_models': ['keypoint_matching/models.zip'],
    'surface_normal_data': ['surface_normal/data_list.zip'],
    'surface_normal_models': ['surface_normal/models.zip'],
    'region_classification_data': ['region_classification/data.zip'],
    'region_classification_models': ['region_classification/models.zip'],
    'semantic_voxel_label_data': ['semantic_voxel_label/data.zip'],
    'semantic_voxel_label_models': ['semantic_voxel_label/models.zip'],
    'minos': ['mp3d_minos.zip'],
    'gibson': ['mp3d_for_gibson.tar.gz'],
    'habitat': ['mp3d_habitat.zip'],
    'pixelsynth': ['mp3d_pixelsynth.zip'],
    'igibson': ['mp3d_for_igibson.zip'],
    'mp360': ['mp3d_360/data_00.zip', 'mp3d_360/data_01.zip', 'mp3d_360/data_02.zip', 'mp3d_360/data_03.zip', 'mp3d_360/data_04.zip', 'mp3d_360/data_05.zip', 'mp3d_360/data_06.zip']
}

def get_release_scans(release_file):
    scans = []
    with urllib.request.urlopen(release_file) as response:
        for scan_line in response:
            scan_id = scan_line.decode('utf-8').rstrip('\r\n')
            if scan_id:
                scans.append(scan_id)
    return scans

def download_release(release_scans, out_dir, file_types):
    print(('Downloading MP release to ' + out_dir + '...'))
    for scan_id in release_scans:
        scan_out_dir = os.path.join(out_dir, scan_id)
        download_scan(scan_id, scan_out_dir, file_types)
    print('Downloaded MP release.')

def download_file(url, out_file):
    out_dir = os.path.dirname(out_file)
    if not os.path.isfile(out_file):
        print('\t' + url + ' > ' + out_file)
        fh, out_file_tmp = tempfile.mkstemp(dir=out_dir)
        os.close(fh)
        urllib.request.urlretrieve(url, out_file_tmp)
        os.rename(out_file_tmp, out_file)
    else:
        print(('WARNING: skipping download of existing file ' + out_file))

def download_scan(scan_id, out_dir, file_types):
    print(('Downloading MP scan ' + scan_id + ' ...'))
    if not os.path.isdir(out_dir):
        os.makedirs(out_dir)
    for ft in file_types:
        url = BASE_URL + RELEASE + '/' + scan_id + '/' + ft + '.zip'
        out_file = os.path.join(out_dir, ft + '.zip')
        download_file(url, out_file)
    print(('Downloaded scan ' + scan_id))

def download_task_data(task_data, out_dir):
    print(('Downloading MP task data for ' + str(task_data) + ' ...'))
    for task_data_id in task_data:
        if task_data_id in TASK_FILES:
            file = TASK_FILES[task_data_id]
            for filepart in file:
                url = BASE_URL + RELEASE_TASKS + '/' + filepart
                localpath = os.path.join(out_dir, filepart)
                localdir = os.path.dirname(localpath)
                if not os.path.isdir(localdir):
                    os.makedirs(localdir)
                download_file(url, localpath)
                print(('Downloaded task data ' + task_data_id))

def main():
    parser = argparse.ArgumentParser(description='Downloads MP public data release.')
    parser.add_argument('-o', '--out_dir', required=True, help='directory in which to download')
    parser.add_argument('--task_data', '--task', dest='task_data', default=[], nargs='+', help='task data files to download.')
    parser.add_argument('--id', default='ALL', help='specific scan id to download or ALL to download entire dataset')
    parser.add_argument('--type', nargs='+', help='specific file types to download.')
    args = parser.parse_args()

    print('By pressing any key to continue you confirm that you have agreed to the MP terms of use as described at:')
    print(TOS_URL)
    print('***')

    # If task_data is specified, download and exit immediately
    if args.task_data:
        if set(args.task_data) & set(TASK_FILES.keys()):
            out_dir = os.path.join(args.out_dir, RELEASE_TASKS)
            download_task_data(args.task_data, out_dir)
            print(('Done downloading task_data for ' + str(args.task_data)))
            return
        else:
            print(('ERROR: Unrecognized task data id: ' + str(args.task_data)))
            return

    release_file = BASE_URL + RELEASE + '.txt'
    release_scans = get_release_scans(release_file)
    file_types = FILETYPES

    if args.type:
        if not set(args.type) & set(FILETYPES):
            print('ERROR: Invalid file type')
            return
        file_types = args.type

    if args.id and args.id != 'ALL':
        scan_id = args.id
        if scan_id not in release_scans:
            print(('ERROR: Invalid scan id: ' + scan_id))
        else:
            out_dir = os.path.join(args.out_dir, RELEASE, scan_id)
            download_scan(scan_id, out_dir, file_types)
    elif args.id == 'ALL' or args.id == 'all':
        out_dir = os.path.join(args.out_dir, RELEASE)
        download_release(release_scans, out_dir, file_types)

if __name__ == "__main__":
    main()
EOF