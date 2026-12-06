import logging

import os
import urllib.request
from urllib.error import URLError, HTTPError
from pathlib import Path

import pandas as pd

from config.load_params import load_params

logger = logging.getLogger("src.data_loading.load_data")

params = load_params("load_data")

def list_files_site_cwru_12khz() -> dict:

  url = params["dataset_url"]

  matlab_files_name = {}

  # Normal
  matlab_files_name["Normal_0.mat"] = url + "/97.mat"
  matlab_files_name["Normal_1.mat"] = url + "/98.mat"
  matlab_files_name["Normal_2.mat"] = url + "/99.mat"
  matlab_files_name["Normal_3.mat"] = url + "/100.mat"

  # DE Inner Race 0.007 inches
  matlab_files_name["DEIR007_0.mat"] = url + "/105.mat"
  matlab_files_name["DEIR007_1.mat"] = url + "/106.mat"
  matlab_files_name["DEIR007_2.mat"] = url + "/107.mat"
  matlab_files_name["DEIR007_3.mat"] = url + "/108.mat"

  # DE Inner Race 0.014 inches
  matlab_files_name["DEIR014_0.mat"] = url + "/169.mat"
  matlab_files_name["DEIR014_1.mat"] = url + "/170.mat"
  matlab_files_name["DEIR014_2.mat"] = url + "/171.mat"
  matlab_files_name["DEIR014_3.mat"] = url + "/172.mat"

  # DE Inner Race 0.021 inches
  matlab_files_name["DEIR021_0.mat"] = url + "/209.mat"
  matlab_files_name["DEIR021_1.mat"] = url + "/210.mat"
  matlab_files_name["DEIR021_2.mat"] = url + "/211.mat"
  matlab_files_name["DEIR021_3.mat"] = url + "/212.mat"

  # DE Inner Race 0.028 inches
  matlab_files_name["DEIR028_0.mat"] = url + "/3001.mat"
  matlab_files_name["DEIR028_1.mat"] = url + "/3002.mat"
  matlab_files_name["DEIR028_2.mat"] = url + "/3003.mat"
  matlab_files_name["DEIR028_3.mat"] = url + "/3004.mat"

  # DE Ball 0.007 inches
  matlab_files_name["DEB007_0.mat"] = url + "/118.mat"
  matlab_files_name["DEB007_1.mat"] = url + "/119.mat"
  matlab_files_name["DEB007_2.mat"] = url + "/120.mat"
  matlab_files_name["DEB007_3.mat"] = url + "/121.mat"

  # DE Ball 0.014 inches
  matlab_files_name["DEB014_0.mat"] = url + "/185.mat"
  matlab_files_name["DEB014_1.mat"] = url + "/186.mat"
  matlab_files_name["DEB014_2.mat"] = url + "/187.mat"
  matlab_files_name["DEB014_3.mat"] = url + "/188.mat"

  # DE Ball 0.021 inches
  matlab_files_name["DEB021_0.mat"] = url + "/222.mat"
  matlab_files_name["DEB021_1.mat"] = url + "/223.mat"
  matlab_files_name["DEB021_2.mat"] = url + "/224.mat"
  matlab_files_name["DEB021_3.mat"] = url + "/225.mat"

  # DE Ball 0.028 inches
  matlab_files_name["DEB028_0.mat"] = url + "/3005.mat"
  matlab_files_name["DEB028_1.mat"] = url + "/3006.mat"
  matlab_files_name["DEB028_2.mat"] = url + "/3007.mat"
  matlab_files_name["DEB028_3.mat"] = url + "/3008.mat"

  # DE Outer race 0.007 inches centered @6:00
  matlab_files_name["DEOR@6_007_0.mat"] = url + "/130.mat"
  matlab_files_name["DEOR@6_007_1.mat"] = url + "/131.mat"
  matlab_files_name["DEOR@6_007_2.mat"] = url + "/132.mat"
  matlab_files_name["DEOR@6_007_3.mat"] = url + "/133.mat"

  # DE Outer race 0.014 inches centered @6:00
  matlab_files_name["DEOR@6_014_0.mat"] = url + "/197.mat"
  matlab_files_name["DEOR@6_014_1.mat"] = url + "/198.mat"
  matlab_files_name["DEOR@6_014_2.mat"] = url + "/199.mat"
  matlab_files_name["DEOR@6_014_3.mat"] = url + "/200.mat"

  # DE Outer race 0.021 inches centered @6:00
  matlab_files_name["DEOR@6_021_0.mat"] = url + "/234.mat"
  matlab_files_name["DEOR@6_021_1.mat"] = url + "/235.mat"
  matlab_files_name["DEOR@6_021_2.mat"] = url + "/236.mat"
  matlab_files_name["DEOR@6_021_3.mat"] = url + "/237.mat"

  # DE Outer race 0.007 inches centered @3:00
  matlab_files_name["DEOR@3_007_0.mat"] = url + "/144.mat"
  matlab_files_name["DEOR@3_007_1.mat"] = url + "/145.mat"
  matlab_files_name["DEOR@3_007_2.mat"] = url + "/146.mat"
  matlab_files_name["DEOR@3_007_3.mat"] = url + "/147.mat"

  # DE Outer race 0.021 inches centered @3:00
  matlab_files_name["DEOR@3_021_0.mat"] = url + "/246.mat"
  matlab_files_name["DEOR@3_021_1.mat"] = url + "/247.mat"
  matlab_files_name["DEOR@3_021_2.mat"] = url + "/248.mat"
  matlab_files_name["DEOR@3_021_3.mat"] = url + "/249.mat"

  # DE Outer race 0.007 inches centered @12:00
  matlab_files_name["DEOR@12_007_0.mat"] = url + "/156.mat"
  matlab_files_name["DEOR@12_007_1.mat"] = url + "/158.mat"
  matlab_files_name["DEOR@12_007_2.mat"] = url + "/159.mat"
  matlab_files_name["DEOR@12_007_3.mat"] = url + "/160.mat"

  # DE Outer race 0.021 inches centered @12:00
  matlab_files_name["DEOR@12_021_0.mat"] = url + "/258.mat"
  matlab_files_name["DEOR@12_021_1.mat"] = url + "/259.mat"
  matlab_files_name["DEOR@12_021_2.mat"] = url + "/260.mat"
  matlab_files_name["DEOR@12_021_3.mat"] = url + "/261.mat"

  return matlab_files_name

def test_active_link(url, filename) -> bool:

    active_link = False

    try:
        with urllib.request.urlopen(url, timeout=5) as response:
            if response.getcode() == 200:
                active_link = True
            else:
                logger.error(f"⚠️ {filename} - The link responded with an unexpected status: {response.getcode()}")

    except HTTPError as e:
        logger.error(f"❌ {filename} - HTTP error to access link: {e.code} - {e.reason}")
    except URLError as e:
        logger.error(f"❌ {filename} - Conection error or invalid URL: {e.reason}")
    except Exception as e:
        logger.error(f"❌ {filename} - Unexpected error: {e}")

    return active_link

def download_file(url, filename, directory):
    
    os.makedirs(directory, exist_ok=True)
    filepath = os.path.join(directory, filename)
    urllib.request.urlretrieve(url, filepath)
    logger.info(f"File {filepath} downloaded successfully!")

def create_metadata_table(filelist) -> pd.DataFrame:
    
    lines = []

    for file in filelist:

        # Extracts only the file name in case it comes with the full path, without the extension
        file_id = os.path.splitext(os.path.basename(file))[0]
        
        # Default variants
        fault_size_in = 0.0
        load_hp = None
        rpm = None
        fs = 12000          # Sample frequency (12 Khz)
        or_position = None  # Defect position on the outer race: 3 o'clock, 6 o'clock, or 12 o'clock

        lower_name = file_id.lower()

        # fault_type e or_position (IR = Inner Race, B = Ball, OR = Outer Race)
        if 'normal' in lower_name:
            fault_type = 'Normal'
        elif 'ir' in lower_name or 'inner' in lower_name:
            fault_type = 'IR'
        elif 'b' in lower_name or 'ball' in lower_name:
            fault_type = 'Ball'
        elif 'or' in lower_name or 'outer' in lower_name:
            fault_type = 'OR'
            
            # Identify the fault location on the outer track (3, 6 or 12 hours)
            if '3' in lower_name: or_position = '3'
            elif '6' in lower_name: or_position = '6'
            elif '12' in lower_name: or_position = '12'

        # fault_size_in (0.007, 0.014, 0.021, 0.028)
        if '007' in lower_name: fault_size_in = 0.007
        elif '014' in lower_name: fault_size_in = 0.014
        elif '021' in lower_name: fault_size_in = 0.021
        elif '028' in lower_name: fault_size_in = 0.028

        # fs (Identifies whether it belongs to the 48k high-sampling category)
        if '48k' in lower_name:
            fs = 48000

        # load_hp e rpm
        # 0 HP -> ~1797 RPM | 1 HP -> ~1772 RPM | 2 HP -> ~1750 RPM | 3 HP -> ~1730 RPM
        if '_0' in lower_name:
            load_hp, rpm = 0, 1797
        elif '_1' in lower_name:
            load_hp, rpm = 1, 1772
        elif '_2' in lower_name:
            load_hp, rpm = 2, 1750
        elif '_3' in lower_name:
            load_hp, rpm = 3, 1730

        # Identifying the bearing
        bearing_id = f"{fault_type}_{fault_size_in}"

        if or_position:
            bearing_id = f"{bearing_id}_{or_position}"

        # Dictionary of the current line
        data_line = {
            'file_id': file_id,
            'fault_type': fault_type,
            'fault_size_in': fault_size_in,
            'load_hp': load_hp,
            'rpm': rpm,
            'fs': fs,
        }

        if or_position:
            data_line['or_position'] = or_position

        data_line['bearing_id'] = bearing_id

        lines.append(data_line)

    df_lines = pd.DataFrame(lines)
    df_lines = df_lines[['file_id', 'fault_type', 'fault_size_in', 'load_hp', 'rpm', 'fs', 'or_position', 'bearing_id']]

    return df_lines

def main() -> None:

    # Download dataset

    dataset_directory = params["dataset_directory"]

    logger.info(f"Download started into directory: {dataset_directory}")

    files = list_files_site_cwru_12khz()

    for file in files.keys():
        if test_active_link(files[file], file):
            download_file(files[file], file, dataset_directory)
    
    logger.info("Download completed!")

    # Create metadata files

    metadata_directory = Path(params["metadata_directory"])

    metadata_file = params["metadata_file"]

    logger.info(f"Create metadata file {metadata_file} started into directory: {metadata_directory}")
    
    extension = "*.mat"
    files = [file for file in metadata_directory.glob(extension) if file.is_file()]

    if files:
        filepath = os.path.join(metadata_directory, metadata_file)
        df_metadata = create_metadata_table(files)
        df_metadata.to_csv(filepath, index=False)

        logger.info("Create metadata completed!")
    else:
        logger.info("Metadata was not created!")

if __name__ == "__main__":
    main()