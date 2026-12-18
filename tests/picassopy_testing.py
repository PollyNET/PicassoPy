#from pathlib import Path
import sys
import os
from datetime import datetime
import numpy as np
import argparse
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import json
from pathlib import Path
from log import logger
import logging
#from ppcpy.io.loadConfigs import *
import ppcpy.io.loadConfigs as loadConfigs
import ppcpy.io.readPollyRawData as readPollyRawData
import ppcpy.interface.picassoProc as picassoProc
import ppcpy.misc.helper as helper
import ppcpy.misc.startscreen as startscreen
#import ppcpy.misc.json2nc_mapping as json2nc_mapping
from ppcpy.io.write2nc import write_channelwise_2_nc_file, write2nc_file, write_profile2nc_file
from ppcpy._version import __version__

## getting root dir of PicassoPy
root_dir0 = Path(__file__).resolve().parent.parent
root_dir = helper.detect_path_type(root_dir0)

## setting config files
picasso_default_config_file = Path(root_dir, 'ppcpy', 'config', 'pollynet_processing_chain_config.json')
polly_default_config_file = Path(root_dir, 'ppcpy', 'config', 'polly_global_config.json')


my_parser = argparse.ArgumentParser(description='PicassoPy PollynetProcessingChain for Polly devices to process polly level0 data to level1 data.')

## Add the arguments
my_parser.add_argument('--date', dest='timestamp',
                       default=None,
                       help='the date of measurement: YYYYMMDD.')
my_parser.add_argument('--device',
                       type=str,
                       default=None,
                       help='the polly device (level1 nc-file).')
my_parser.add_argument('--base_dir',
                       type=str,
                       default='/data/level0/polly',
                       help='the directory of level0 polly data and logbook-files.')
my_parser.add_argument('--picasso_config_file',
                       type=str,
                       default=None,
                       #default=picasso_default_config_file,
                       help='the json-type picasso config-file, default is ppcpy/config/pollynet_processing_chain_config.json')
my_parser.add_argument('--level0_file_to_process',
                       type=str,
                       default=None,
                       help='specify a level0 polly file to be processed')
my_parser.add_argument('--merge_to_single_24h_file',
                       action='store_true',
                       help='Flag to activate merging of multiple level0 files from one day to a single 24h file.')
my_parser.add_argument('--preproc_only',
                        action='store_true',
                        help='switch to run only the preprocessing, including the storage of SNR, BG and RCS files')

## init parser
args = my_parser.parse_args()

if args.timestamp != None and args.device != None:
    pass
elif args.timestamp == None:
    print('No timestamp specified. Aborting')
    sys.exit(1)
elif args.device == None:
    print('No device specified. Aborting')
    sys.exit(1)
if args.picasso_config_file == None:
    print('No picasso config file specified. Aborting')
    sys.exit(1)

## start_screen
startscreen.startscreen()

## loading configs as dicts
picasso_config_dict = loadConfigs.loadPicassoConfig(args.picasso_config_file, picasso_default_config_file)
polly_config_array = loadConfigs.readPollyNetConfigLinkTable(
    picasso_config_dict['pollynet_config_link_file'], timestamp=args.timestamp, device=args.device
)

polly_config_file = str(polly_config_array['Config file'].to_string(index=False)).strip()
polly_device = str(polly_config_array['Instrument'].to_string(index=False)).strip()
polly_location = str(polly_config_array['Location'].to_string(index=False)).strip()
polly_asl = str(polly_config_array['asl.'].to_string(index=False)).strip()
polly_latitude = str(polly_config_array['Latitude'].to_string(index=False)).strip()
polly_longitude = str(polly_config_array['Longitude'].to_string(index=False)).strip()

output_path = Path(picasso_config_dict["fileinfo_new"]).parent
if polly_config_file:
    polly_config_file_fullname = Path(picasso_config_dict['polly_config_folder'], polly_config_file)
else:
    polly_config_file_fullname = polly_default_config_file

polly_config_dict = loadConfigs.getPollyConfigfromArray(polly_config_array, picasso_config_dict)
polly_config_dict = loadConfigs.checkPollyConfigDict(polly_config_dict)


## adding some information from pollynet_config_link_file (xlsx-file) to polly_config_dict
polly_config_dict['name'] = polly_device
polly_config_dict['site'] = polly_location
polly_config_dict['asl'] = polly_asl
polly_config_dict['lat'] = polly_latitude
polly_config_dict['lon'] = polly_longitude


## level0 file dependent configuration
rawfile_fullname = None
if args.level0_file_to_process != None:
    rawfile_fullname = args.level0_file_to_process
elif args.level0_file_to_process == None and args.merge_to_single_24h_file == True:
    rawfile_fullname = helper.concat_files(timestamp=args.timestamp, device=args.device, raw_folder=args.base_dir, output_path=output_path)
elif args.level0_file_to_process == None and args.merge_to_single_24h_file != True:
    dt_obj = datetime.strptime(args.timestamp, "%Y%m%d")
    formatted_ts = dt_obj.strftime("%Y_%m_%d")
    formatted_Y =  dt_obj.strftime("%Y")
    folder_to_look = Path(args.base_dir, args.device, formatted_Y)
    
    for file in folder_to_look.glob(f"{formatted_ts}_*.nc"):
        if file.is_file():
            rawfile_fullname = file


## reading level0 polly-nc-file and output as dict
if rawfile_fullname:
    rawfile = helper.detect_path_type(rawfile_fullname)
else:
    print('No level0-file specified or merging option is not set. Aborting.')
    sys.exit(1)

rawdata_dict = readPollyRawData.readPollyRawData(filename=rawfile)


## initate picasso-object from class PicassoProc
data_cube = picassoProc.PicassoProc(rawdata_dict, polly_config_dict, picasso_config_dict)

# print(crash)
## reset date if date in filename differs date within nc-file 
data_cube.reset_date_infile()

## checking for correct mshots
data_cube.check_for_correct_mshots()

## setting channelTags
data_cube.setChannelTags()

## adding some infos to the polly_config_dict
data_cube.adding_retrieving_infos_2_polly_config_dict()

## Fixing first range gate height variable if falsly configured
if isinstance(polly_config_dict["first_range_gate_height"], str) or isinstance(polly_config_dict["first_range_gate_height"], float):
    polly_config_dict["first_range_gate_height"] = [data_cube.polly_config_dict["first_range_gate_height"]] * len(data_cube.polly_config_dict["first_range_gate_indx"])
    logging.warning('first_range_gate_height is set to just one number in the config-file, and was now replaced by a list for all channels')

## check for correct date in nc-file
data_cube.reset_date_infile()

## preprocessing
data_cube.preprocessing()

## Save high resolution signal-to-noise ratio, background, and range corrected signal
for prod in ["BG", "BG_upper", "SNR", "RCS"]:
    helper.channel_2_variable_mapping(data_retrievals=data_cube.retrievals_highres, var=prod, channeltags_dict=data_cube.channel_dict)

write_channelwise_2_nc_file(data_cube=data_cube,prod_ls=["BG", "SNR", "RCS"])

if args.preproc_only:
    exit()

## Detect and flag saturated signal
data_cube.SaturationDetect()

## Delta 90 polarization calibration
data_cube.polarizationCaliD90()

## Apply cloud screening
data_cube.cloudScreen()

## Segmentate cloud free groups
data_cube.cloudFreeSeg()

## Aggregate background, background corrected signal, and range corrected signal
data_cube.aggregate_profiles()

## Overwriting the meteo data paths (manual test version):
data_cube.polly_config_dict['meteorDataSource'] = 'nc_cloudnet'
data_cube.polly_config_dict['meteo_folder'] = 'test_case_data'
data_cube.polly_config_dict['meteo_folder'] = "/home/user/picassopy/PicassoPy/tests/test_case_data"
data_cube.polly_config_dict['meteo_file'] = r"[\\/]{0:%Y%m%d}_.*\.nc"

# ## Overwriting the meteo data paths (automated version):
# site = polly_config_dict['site'].lower()
# data_cube.polly_config_dict['meteorDataSource'] = 'nc_cloudnet'
# data_cube.polly_config_dict['meteo_folder'] = f'/home/b/b384143/model_ecmwf/{site}'
# data_cube.polly_config_dict['meteo_file'] = ".*/{0:%Y}/{0:%Y%m%d}.*.nc"

## Load meteorological data
data_cube.loadMeteo()

## Calculate molecular profiles
data_cube.calcMolecular()

## Water Vapor Calibration
data_cube.watervaporCali()

## Rayleigh-fit procedure
data_cube.rayleighFit()

## Molecular polarization calibration 
data_cube.polly_config_dict['flagMolDepolCali'] = False # Molecular depol. claibration does not currently work
data_cube.polarizationCaliMol()

## GHK-transmission correction
data_cube.transCor()

## Aggregate GHK-transmission corrected profiles
if 'sigTCor' and 'BGTCor' in data_cube.retrievals_highres:
    data_cube.aggregate_profiles(var=['sigTCor', 'BGTCor'])

## Klett retrieval for GHK-transmission corrected profiles
data_cube.retrievalKlett(nr=True)

## Raman retrieval for GHK-transmission corrected profiles
data_cube.retrievalRaman(nr=True)

## Calculate overlap function
data_cube.overlapCalc()

## Fix spike in lower bins
data_cube.overlapFixLowestBins()

## Apply overlap correction
data_cube.overlapCor()

## Aggregate overlap corrected profiles
if 'sigOLCor' and 'BGOLCor' in data_cube.retrievals_highres:
    data_cube.aggregate_profiles(var=['sigOLCor', 'BGOLCor'])

## Klett retrieval for overlap corrected profiles
data_cube.retrievalKlett(oc=True)

## Raman retrieval for overlap corrected profiles
data_cube.retrievalRaman(oc=True)

## Volume and particle depolarization
data_cube.calcDepol()

## Ångström ratios
data_cube.Angstroem()

# print('avail_optical_profiles', data_cube.retrievals_profile['avail_optical_profiles'])

## Lidar calibration for both Klett and Raman retrieval
data_cube.LidarCalibration()

## write to sqlite-db
base_dir = Path(data_cube.picasso_config_dict['results_folder'])
db_path = base_dir.joinpath(polly_device, polly_config_dict['calibrationDB'])

## Store calibration constants in database
data_cube.write_2_sql_db(db_path=str(db_path), parameter='DC', method='D90')
data_cube.write_2_sql_db(db_path=str(db_path), parameter='DC', method='transfer')
data_cube.write_2_sql_db(db_path=str(db_path), parameter='WVC', method='model_profile')
data_cube.write_2_sql_db(db_path=str(db_path), parameter='WVC', method='model_regression')
data_cube.write_2_sql_db(db_path=str(db_path), parameter='LC', method='raman')
data_cube.write_2_sql_db(db_path=str(db_path), parameter='LC', method='klett')

## Save retrieved optical profiles
write_profile2nc_file(data_cube=data_cube, prod_ls=["overlap_profiles"])
write_profile2nc_file(data_cube=data_cube, prod_ls=["profiles", "NR_profiles", "OC_profiles"])

## Highres attenuated backscatter and volume depolarization
data_cube.attBsc_volDepol()

## Highres molecular signal
data_cube.molecularHighres()

## Quality mask of signal
data_cube.estQualityMask()

## Highres water vapor mixing ratio
data_cube.wvmr()

## saving high-resolution retrievals
write2nc_file(data_cube=data_cube, prod_ls=["att_bsc", "NR_att_bsc", "OC_att_bsc", "vol_depol", "WVMR_RH"])

## Calculating Quasi retrievals and target classification
data_cube.quasiV1()
data_cube.quasiV2()

## saving high-resolution quasi retrievals and target classification to nc files
write2nc_file(data_cube=data_cube, prod_ls=["quasi_results", "quasi_results_V2", "target_classification", "target_classification_V2"])

logging.info("Processing finished")