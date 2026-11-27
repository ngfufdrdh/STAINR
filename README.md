This is the code for "STA-INR: implicit neural representation for spatial transcriptomics data augmentation and missing spot generation"

Firstly, you need to prepare your dataset. The data link is mentioned in the manuscript. However, we strongly recommend using the samples from [HEST-1k](https://github.com/mahmoodlab/HEST).

PRAD1: MEND154, MEND156, MEND157, MEND158, MEND159, MEND160, MEND161    
PRAD2: MEND139 ~ MEND153    
CRC: ZEN40, ZEN41, ZEN42, ZEN44, ZEN47, ZEN49    
PDAC: NCBI569 ~ NCBI572    
RCC: INT1 ~ INR12    

Second, you need to run st_preprocess.py and image_preprocess.py to generate image features and new st. Please make sure to update the relevant paths.

Finally, please run the files in the mian folder to train the model. Run train_val_stage_1.py, save_latent.py, and train_val_stage_2.py in sequence. Make sure to update the relevant file paths and configure --get_latent and --get_graphExp in config.py according to the provided instructions.

You can download the UNI weights from here: https://github.com/mahmoodlab/UNI
