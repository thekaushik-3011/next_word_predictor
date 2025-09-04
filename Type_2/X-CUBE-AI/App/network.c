/**
  ******************************************************************************
  * @file    network.c
  * @author  AST Embedded Analytics Research Platform
  * @date    2025-04-22T21:40:41+0530
  * @brief   AI Tool Automatic Code Generator for Embedded NN computing
  ******************************************************************************
  * @attention
  *
  * Copyright (c) 2025 STMicroelectronics.
  * All rights reserved.
  *
  * This software is licensed under terms that can be found in the LICENSE file
  * in the root directory of this software component.
  * If no LICENSE file comes with this software, it is provided AS-IS.
  ******************************************************************************
  */


#include "network.h"
#include "network_data.h"

#include "ai_platform.h"
#include "ai_platform_interface.h"
#include "ai_math_helpers.h"

#include "core_common.h"
#include "core_convert.h"

#include "layers.h"



#undef AI_NET_OBJ_INSTANCE
#define AI_NET_OBJ_INSTANCE g_network
 
#undef AI_NETWORK_MODEL_SIGNATURE
#define AI_NETWORK_MODEL_SIGNATURE     "0xb00791ccee21ebb0e294ce5470edfc23"

#ifndef AI_TOOLS_REVISION_ID
#define AI_TOOLS_REVISION_ID     ""
#endif

#undef AI_TOOLS_DATE_TIME
#define AI_TOOLS_DATE_TIME   "2025-04-22T21:40:41+0530"

#undef AI_TOOLS_COMPILE_TIME
#define AI_TOOLS_COMPILE_TIME    __DATE__ " " __TIME__

#undef AI_NETWORK_N_BATCHES
#define AI_NETWORK_N_BATCHES         (1)

static ai_ptr g_network_activations_map[1] = AI_C_ARRAY_INIT;
static ai_ptr g_network_weights_map[1] = AI_C_ARRAY_INIT;



/**  Array declarations section  **********************************************/
/* Array#0 */
AI_ARRAY_OBJ_DECLARE(
  gemm_73_bias_0_conversion_output_array, AI_ARRAY_FORMAT_FLOAT,
  NULL, NULL, 1, AI_STATIC)

/* Array#1 */
AI_ARRAY_OBJ_DECLARE(
  gemm_65_bias_0_2_gemm_65_conversion_output_array, AI_ARRAY_FORMAT_FLOAT,
  NULL, NULL, 1, AI_STATIC)

/* Array#2 */
AI_ARRAY_OBJ_DECLARE(
  gemm_22_bias_0_2_gemm_22_conversion_output_array, AI_ARRAY_FORMAT_FLOAT,
  NULL, NULL, 1, AI_STATIC)

/* Array#3 */
AI_ARRAY_OBJ_DECLARE(
  gemm_14_bias_0_2_gemm_14_conversion_output_array, AI_ARRAY_FORMAT_FLOAT,
  NULL, NULL, 1, AI_STATIC)

/* Array#4 */
AI_ARRAY_OBJ_DECLARE(
  serving_default_keras_tensor_760_output_array, AI_ARRAY_FORMAT_S8|AI_FMT_FLAG_IS_IO,
  NULL, NULL, 5, AI_STATIC)

/* Array#5 */
AI_ARRAY_OBJ_DECLARE(
  conversion_0_output_array, AI_ARRAY_FORMAT_FLOAT,
  NULL, NULL, 5, AI_STATIC)

/* Array#6 */
AI_ARRAY_OBJ_DECLARE(
  cast_1_output_array, AI_ARRAY_FORMAT_S32,
  NULL, NULL, 5, AI_STATIC)

/* Array#7 */
AI_ARRAY_OBJ_DECLARE(
  eltwise_3_output_array, AI_ARRAY_FORMAT_S32,
  NULL, NULL, 5, AI_STATIC)

/* Array#8 */
AI_ARRAY_OBJ_DECLARE(
  eltwise_2_output_array, AI_ARRAY_FORMAT_BOOL,
  NULL, NULL, 5, AI_STATIC)

/* Array#9 */
AI_ARRAY_OBJ_DECLARE(
  where_4_output_array, AI_ARRAY_FORMAT_S32,
  NULL, NULL, 5, AI_STATIC)

/* Array#10 */
AI_ARRAY_OBJ_DECLARE(
  gather_5_output_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 160, AI_STATIC)

/* Array#11 */
AI_ARRAY_OBJ_DECLARE(
  gemm_6_output_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 320, AI_STATIC)

/* Array#12 */
AI_ARRAY_OBJ_DECLARE(
  eltwise_8_output_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 320, AI_STATIC)

/* Array#13 */
AI_ARRAY_OBJ_DECLARE(
  transpose_13_output_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 320, AI_STATIC)

/* Array#14 */
AI_ARRAY_OBJ_DECLARE(
  transpose_13_0_1_gemm_14_conversion_output_array, AI_ARRAY_FORMAT_FLOAT,
  NULL, NULL, 320, AI_STATIC)

/* Array#15 */
AI_ARRAY_OBJ_DECLARE(
  gemm_9_output_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 320, AI_STATIC)

/* Array#16 */
AI_ARRAY_OBJ_DECLARE(
  eltwise_11_output_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 320, AI_STATIC)

/* Array#17 */
AI_ARRAY_OBJ_DECLARE(
  transpose_12_output_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 320, AI_STATIC)

/* Array#18 */
AI_ARRAY_OBJ_DECLARE(
  transpose_12_0_0_gemm_14_conversion_output_array, AI_ARRAY_FORMAT_FLOAT,
  NULL, NULL, 320, AI_STATIC)

/* Array#19 */
AI_ARRAY_OBJ_DECLARE(
  gemm_14_output_array, AI_ARRAY_FORMAT_FLOAT,
  NULL, NULL, 50, AI_STATIC)

/* Array#20 */
AI_ARRAY_OBJ_DECLARE(
  gemm_14_0_0_eltwise_15_conversion_output_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 50, AI_STATIC)

/* Array#21 */
AI_ARRAY_OBJ_DECLARE(
  eltwise_15_output_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 50, AI_STATIC)

/* Array#22 */
AI_ARRAY_OBJ_DECLARE(
  nl_17_output_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 50, AI_STATIC)

/* Array#23 */
AI_ARRAY_OBJ_DECLARE(
  nl_17_0_0_gemm_22_conversion_output_array, AI_ARRAY_FORMAT_FLOAT,
  NULL, NULL, 50, AI_STATIC)

/* Array#24 */
AI_ARRAY_OBJ_DECLARE(
  gemm_18_output_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 320, AI_STATIC)

/* Array#25 */
AI_ARRAY_OBJ_DECLARE(
  eltwise_20_output_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 320, AI_STATIC)

/* Array#26 */
AI_ARRAY_OBJ_DECLARE(
  transpose_21_output_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 320, AI_STATIC)

/* Array#27 */
AI_ARRAY_OBJ_DECLARE(
  transpose_21_0_1_gemm_22_conversion_output_array, AI_ARRAY_FORMAT_FLOAT,
  NULL, NULL, 320, AI_STATIC)

/* Array#28 */
AI_ARRAY_OBJ_DECLARE(
  gemm_22_output_array, AI_ARRAY_FORMAT_FLOAT,
  NULL, NULL, 320, AI_STATIC)

/* Array#29 */
AI_ARRAY_OBJ_DECLARE(
  gemm_22_0_0_transpose_24_conversion_output_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 320, AI_STATIC)

/* Array#30 */
AI_ARRAY_OBJ_DECLARE(
  transpose_24_output_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 320, AI_STATIC)

/* Array#31 */
AI_ARRAY_OBJ_DECLARE(
  gemm_26_output_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 160, AI_STATIC)

/* Array#32 */
AI_ARRAY_OBJ_DECLARE(
  eltwise_27_output_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 160, AI_STATIC)

/* Array#33 */
AI_ARRAY_OBJ_DECLARE(
  eltwise_27_0_0_reduce_28_conversion_output_array, AI_ARRAY_FORMAT_FLOAT,
  NULL, NULL, 160, AI_STATIC)

/* Array#34 */
AI_ARRAY_OBJ_DECLARE(
  reduce_28_output_array, AI_ARRAY_FORMAT_FLOAT,
  NULL, NULL, 5, AI_STATIC)

/* Array#35 */
AI_ARRAY_OBJ_DECLARE(
  reduce_28_Mul_output_array, AI_ARRAY_FORMAT_FLOAT,
  NULL, NULL, 5, AI_STATIC)

/* Array#36 */
AI_ARRAY_OBJ_DECLARE(
  reduce_28_Mul_0_0_conversion_29_conversion_output_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 5, AI_STATIC)

/* Array#37 */
AI_ARRAY_OBJ_DECLARE(
  reduce_28_Mul_0_0_conversion_29_conversion_0_1_eltwise_32_conversion_output_array, AI_ARRAY_FORMAT_FLOAT,
  NULL, NULL, 5, AI_STATIC)

/* Array#38 */
AI_ARRAY_OBJ_DECLARE(
  eltwise_32_output_array, AI_ARRAY_FORMAT_FLOAT,
  NULL, NULL, 160, AI_STATIC)

/* Array#39 */
AI_ARRAY_OBJ_DECLARE(
  reduce_33_output_array, AI_ARRAY_FORMAT_FLOAT,
  NULL, NULL, 5, AI_STATIC)

/* Array#40 */
AI_ARRAY_OBJ_DECLARE(
  reduce_33_Mul_output_array, AI_ARRAY_FORMAT_FLOAT,
  NULL, NULL, 5, AI_STATIC)

/* Array#41 */
AI_ARRAY_OBJ_DECLARE(
  reduce_33_Mul_0_0_eltwise_34_conversion_output_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 5, AI_STATIC)

/* Array#42 */
AI_ARRAY_OBJ_DECLARE(
  eltwise_34_output_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 5, AI_STATIC)

/* Array#43 */
AI_ARRAY_OBJ_DECLARE(
  nl_35_output_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 5, AI_STATIC)

/* Array#44 */
AI_ARRAY_OBJ_DECLARE(
  eltwise_36_output_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 160, AI_STATIC)

/* Array#45 */
AI_ARRAY_OBJ_DECLARE(
  eltwise_39_output_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 160, AI_STATIC)

/* Array#46 */
AI_ARRAY_OBJ_DECLARE(
  conversion_29_output_array, AI_ARRAY_FORMAT_FLOAT,
  NULL, NULL, 5, AI_STATIC)

/* Array#47 */
AI_ARRAY_OBJ_DECLARE(
  nl_30_output_array, AI_ARRAY_FORMAT_FLOAT,
  NULL, NULL, 5, AI_STATIC)

/* Array#48 */
AI_ARRAY_OBJ_DECLARE(
  conversion_31_output_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 5, AI_STATIC)

/* Array#49 */
AI_ARRAY_OBJ_DECLARE(
  eltwise_37_output_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 160, AI_STATIC)

/* Array#50 */
AI_ARRAY_OBJ_DECLARE(
  eltwise_38_output_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 160, AI_STATIC)

/* Array#51 */
AI_ARRAY_OBJ_DECLARE(
  eltwise_40_output_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 160, AI_STATIC)

/* Array#52 */
AI_ARRAY_OBJ_DECLARE(
  gemm_41_output_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 320, AI_STATIC)

/* Array#53 */
AI_ARRAY_OBJ_DECLARE(
  gemm_42_output_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 160, AI_STATIC)

/* Array#54 */
AI_ARRAY_OBJ_DECLARE(
  eltwise_43_output_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 160, AI_STATIC)

/* Array#55 */
AI_ARRAY_OBJ_DECLARE(
  eltwise_43_0_0_reduce_44_conversion_output_array, AI_ARRAY_FORMAT_FLOAT,
  NULL, NULL, 160, AI_STATIC)

/* Array#56 */
AI_ARRAY_OBJ_DECLARE(
  reduce_44_output_array, AI_ARRAY_FORMAT_FLOAT,
  NULL, NULL, 5, AI_STATIC)

/* Array#57 */
AI_ARRAY_OBJ_DECLARE(
  reduce_44_Mul_output_array, AI_ARRAY_FORMAT_FLOAT,
  NULL, NULL, 5, AI_STATIC)

/* Array#58 */
AI_ARRAY_OBJ_DECLARE(
  reduce_44_Mul_0_0_conversion_45_conversion_output_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 5, AI_STATIC)

/* Array#59 */
AI_ARRAY_OBJ_DECLARE(
  reduce_44_Mul_0_0_conversion_45_conversion_0_1_eltwise_48_conversion_output_array, AI_ARRAY_FORMAT_FLOAT,
  NULL, NULL, 5, AI_STATIC)

/* Array#60 */
AI_ARRAY_OBJ_DECLARE(
  eltwise_48_output_array, AI_ARRAY_FORMAT_FLOAT,
  NULL, NULL, 160, AI_STATIC)

/* Array#61 */
AI_ARRAY_OBJ_DECLARE(
  reduce_49_output_array, AI_ARRAY_FORMAT_FLOAT,
  NULL, NULL, 5, AI_STATIC)

/* Array#62 */
AI_ARRAY_OBJ_DECLARE(
  reduce_49_Mul_output_array, AI_ARRAY_FORMAT_FLOAT,
  NULL, NULL, 5, AI_STATIC)

/* Array#63 */
AI_ARRAY_OBJ_DECLARE(
  reduce_49_Mul_0_0_eltwise_50_conversion_output_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 5, AI_STATIC)

/* Array#64 */
AI_ARRAY_OBJ_DECLARE(
  eltwise_50_output_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 5, AI_STATIC)

/* Array#65 */
AI_ARRAY_OBJ_DECLARE(
  nl_51_output_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 5, AI_STATIC)

/* Array#66 */
AI_ARRAY_OBJ_DECLARE(
  eltwise_52_output_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 160, AI_STATIC)

/* Array#67 */
AI_ARRAY_OBJ_DECLARE(
  eltwise_55_output_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 160, AI_STATIC)

/* Array#68 */
AI_ARRAY_OBJ_DECLARE(
  conversion_45_output_array, AI_ARRAY_FORMAT_FLOAT,
  NULL, NULL, 5, AI_STATIC)

/* Array#69 */
AI_ARRAY_OBJ_DECLARE(
  nl_46_output_array, AI_ARRAY_FORMAT_FLOAT,
  NULL, NULL, 5, AI_STATIC)

/* Array#70 */
AI_ARRAY_OBJ_DECLARE(
  conversion_47_output_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 5, AI_STATIC)

/* Array#71 */
AI_ARRAY_OBJ_DECLARE(
  eltwise_53_output_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 160, AI_STATIC)

/* Array#72 */
AI_ARRAY_OBJ_DECLARE(
  eltwise_54_output_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 160, AI_STATIC)

/* Array#73 */
AI_ARRAY_OBJ_DECLARE(
  eltwise_56_output_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 160, AI_STATIC)

/* Array#74 */
AI_ARRAY_OBJ_DECLARE(
  gemm_57_output_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 320, AI_STATIC)

/* Array#75 */
AI_ARRAY_OBJ_DECLARE(
  eltwise_59_output_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 320, AI_STATIC)

/* Array#76 */
AI_ARRAY_OBJ_DECLARE(
  transpose_64_output_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 320, AI_STATIC)

/* Array#77 */
AI_ARRAY_OBJ_DECLARE(
  transpose_64_0_1_gemm_65_conversion_output_array, AI_ARRAY_FORMAT_FLOAT,
  NULL, NULL, 320, AI_STATIC)

/* Array#78 */
AI_ARRAY_OBJ_DECLARE(
  gemm_60_output_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 320, AI_STATIC)

/* Array#79 */
AI_ARRAY_OBJ_DECLARE(
  eltwise_62_output_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 320, AI_STATIC)

/* Array#80 */
AI_ARRAY_OBJ_DECLARE(
  transpose_63_output_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 320, AI_STATIC)

/* Array#81 */
AI_ARRAY_OBJ_DECLARE(
  transpose_63_0_0_gemm_65_conversion_output_array, AI_ARRAY_FORMAT_FLOAT,
  NULL, NULL, 320, AI_STATIC)

/* Array#82 */
AI_ARRAY_OBJ_DECLARE(
  gemm_65_output_array, AI_ARRAY_FORMAT_FLOAT,
  NULL, NULL, 50, AI_STATIC)

/* Array#83 */
AI_ARRAY_OBJ_DECLARE(
  gemm_65_0_0_eltwise_66_conversion_output_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 50, AI_STATIC)

/* Array#84 */
AI_ARRAY_OBJ_DECLARE(
  eltwise_66_output_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 50, AI_STATIC)

/* Array#85 */
AI_ARRAY_OBJ_DECLARE(
  nl_68_output_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 50, AI_STATIC)

/* Array#86 */
AI_ARRAY_OBJ_DECLARE(
  nl_68_0_0_gemm_73_conversion_output_array, AI_ARRAY_FORMAT_FLOAT,
  NULL, NULL, 50, AI_STATIC)

/* Array#87 */
AI_ARRAY_OBJ_DECLARE(
  gemm_69_output_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 320, AI_STATIC)

/* Array#88 */
AI_ARRAY_OBJ_DECLARE(
  eltwise_71_output_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 320, AI_STATIC)

/* Array#89 */
AI_ARRAY_OBJ_DECLARE(
  transpose_72_output_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 320, AI_STATIC)

/* Array#90 */
AI_ARRAY_OBJ_DECLARE(
  transpose_72_0_1_gemm_73_conversion_output_array, AI_ARRAY_FORMAT_FLOAT,
  NULL, NULL, 320, AI_STATIC)

/* Array#91 */
AI_ARRAY_OBJ_DECLARE(
  gemm_73_output_array, AI_ARRAY_FORMAT_FLOAT,
  NULL, NULL, 320, AI_STATIC)

/* Array#92 */
AI_ARRAY_OBJ_DECLARE(
  gemm_73_0_0_transpose_75_conversion_output_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 320, AI_STATIC)

/* Array#93 */
AI_ARRAY_OBJ_DECLARE(
  transpose_75_output_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 320, AI_STATIC)

/* Array#94 */
AI_ARRAY_OBJ_DECLARE(
  gemm_77_output_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 160, AI_STATIC)

/* Array#95 */
AI_ARRAY_OBJ_DECLARE(
  eltwise_78_output_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 160, AI_STATIC)

/* Array#96 */
AI_ARRAY_OBJ_DECLARE(
  eltwise_78_0_0_reduce_79_conversion_output_array, AI_ARRAY_FORMAT_FLOAT,
  NULL, NULL, 160, AI_STATIC)

/* Array#97 */
AI_ARRAY_OBJ_DECLARE(
  reduce_79_output_array, AI_ARRAY_FORMAT_FLOAT,
  NULL, NULL, 5, AI_STATIC)

/* Array#98 */
AI_ARRAY_OBJ_DECLARE(
  reduce_79_Mul_output_array, AI_ARRAY_FORMAT_FLOAT,
  NULL, NULL, 5, AI_STATIC)

/* Array#99 */
AI_ARRAY_OBJ_DECLARE(
  reduce_79_Mul_0_0_conversion_80_conversion_output_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 5, AI_STATIC)

/* Array#100 */
AI_ARRAY_OBJ_DECLARE(
  reduce_79_Mul_0_0_conversion_80_conversion_0_1_eltwise_83_conversion_output_array, AI_ARRAY_FORMAT_FLOAT,
  NULL, NULL, 5, AI_STATIC)

/* Array#101 */
AI_ARRAY_OBJ_DECLARE(
  eltwise_83_output_array, AI_ARRAY_FORMAT_FLOAT,
  NULL, NULL, 160, AI_STATIC)

/* Array#102 */
AI_ARRAY_OBJ_DECLARE(
  reduce_84_output_array, AI_ARRAY_FORMAT_FLOAT,
  NULL, NULL, 5, AI_STATIC)

/* Array#103 */
AI_ARRAY_OBJ_DECLARE(
  reduce_84_Mul_output_array, AI_ARRAY_FORMAT_FLOAT,
  NULL, NULL, 5, AI_STATIC)

/* Array#104 */
AI_ARRAY_OBJ_DECLARE(
  reduce_84_Mul_0_0_eltwise_85_conversion_output_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 5, AI_STATIC)

/* Array#105 */
AI_ARRAY_OBJ_DECLARE(
  eltwise_85_output_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 5, AI_STATIC)

/* Array#106 */
AI_ARRAY_OBJ_DECLARE(
  nl_86_output_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 5, AI_STATIC)

/* Array#107 */
AI_ARRAY_OBJ_DECLARE(
  eltwise_87_output_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 160, AI_STATIC)

/* Array#108 */
AI_ARRAY_OBJ_DECLARE(
  eltwise_90_output_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 160, AI_STATIC)

/* Array#109 */
AI_ARRAY_OBJ_DECLARE(
  conversion_80_output_array, AI_ARRAY_FORMAT_FLOAT,
  NULL, NULL, 5, AI_STATIC)

/* Array#110 */
AI_ARRAY_OBJ_DECLARE(
  nl_81_output_array, AI_ARRAY_FORMAT_FLOAT,
  NULL, NULL, 5, AI_STATIC)

/* Array#111 */
AI_ARRAY_OBJ_DECLARE(
  conversion_82_output_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 5, AI_STATIC)

/* Array#112 */
AI_ARRAY_OBJ_DECLARE(
  eltwise_88_output_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 160, AI_STATIC)

/* Array#113 */
AI_ARRAY_OBJ_DECLARE(
  eltwise_89_output_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 160, AI_STATIC)

/* Array#114 */
AI_ARRAY_OBJ_DECLARE(
  eltwise_91_output_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 160, AI_STATIC)

/* Array#115 */
AI_ARRAY_OBJ_DECLARE(
  gemm_92_output_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 320, AI_STATIC)

/* Array#116 */
AI_ARRAY_OBJ_DECLARE(
  gemm_93_output_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 160, AI_STATIC)

/* Array#117 */
AI_ARRAY_OBJ_DECLARE(
  eltwise_94_output_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 160, AI_STATIC)

/* Array#118 */
AI_ARRAY_OBJ_DECLARE(
  eltwise_94_0_0_reduce_95_conversion_output_array, AI_ARRAY_FORMAT_FLOAT,
  NULL, NULL, 160, AI_STATIC)

/* Array#119 */
AI_ARRAY_OBJ_DECLARE(
  reduce_95_output_array, AI_ARRAY_FORMAT_FLOAT,
  NULL, NULL, 5, AI_STATIC)

/* Array#120 */
AI_ARRAY_OBJ_DECLARE(
  reduce_95_Mul_output_array, AI_ARRAY_FORMAT_FLOAT,
  NULL, NULL, 5, AI_STATIC)

/* Array#121 */
AI_ARRAY_OBJ_DECLARE(
  reduce_95_Mul_0_0_conversion_96_conversion_output_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 5, AI_STATIC)

/* Array#122 */
AI_ARRAY_OBJ_DECLARE(
  reduce_95_Mul_0_0_conversion_96_conversion_0_1_eltwise_99_conversion_output_array, AI_ARRAY_FORMAT_FLOAT,
  NULL, NULL, 5, AI_STATIC)

/* Array#123 */
AI_ARRAY_OBJ_DECLARE(
  eltwise_99_output_array, AI_ARRAY_FORMAT_FLOAT,
  NULL, NULL, 160, AI_STATIC)

/* Array#124 */
AI_ARRAY_OBJ_DECLARE(
  reduce_100_output_array, AI_ARRAY_FORMAT_FLOAT,
  NULL, NULL, 5, AI_STATIC)

/* Array#125 */
AI_ARRAY_OBJ_DECLARE(
  reduce_100_Mul_output_array, AI_ARRAY_FORMAT_FLOAT,
  NULL, NULL, 5, AI_STATIC)

/* Array#126 */
AI_ARRAY_OBJ_DECLARE(
  reduce_100_Mul_0_0_eltwise_101_conversion_output_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 5, AI_STATIC)

/* Array#127 */
AI_ARRAY_OBJ_DECLARE(
  eltwise_101_output_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 5, AI_STATIC)

/* Array#128 */
AI_ARRAY_OBJ_DECLARE(
  nl_102_output_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 5, AI_STATIC)

/* Array#129 */
AI_ARRAY_OBJ_DECLARE(
  eltwise_103_output_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 160, AI_STATIC)

/* Array#130 */
AI_ARRAY_OBJ_DECLARE(
  eltwise_106_output_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 160, AI_STATIC)

/* Array#131 */
AI_ARRAY_OBJ_DECLARE(
  conversion_96_output_array, AI_ARRAY_FORMAT_FLOAT,
  NULL, NULL, 5, AI_STATIC)

/* Array#132 */
AI_ARRAY_OBJ_DECLARE(
  nl_97_output_array, AI_ARRAY_FORMAT_FLOAT,
  NULL, NULL, 5, AI_STATIC)

/* Array#133 */
AI_ARRAY_OBJ_DECLARE(
  conversion_98_output_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 5, AI_STATIC)

/* Array#134 */
AI_ARRAY_OBJ_DECLARE(
  eltwise_104_output_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 160, AI_STATIC)

/* Array#135 */
AI_ARRAY_OBJ_DECLARE(
  eltwise_105_output_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 160, AI_STATIC)

/* Array#136 */
AI_ARRAY_OBJ_DECLARE(
  eltwise_107_output_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 160, AI_STATIC)

/* Array#137 */
AI_ARRAY_OBJ_DECLARE(
  slice_108_gather_0_output_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 32, AI_STATIC)

/* Array#138 */
AI_ARRAY_OBJ_DECLARE(
  gemm_109_output_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 100, AI_STATIC)

/* Array#139 */
AI_ARRAY_OBJ_DECLARE(
  nl_110_output_array, AI_ARRAY_FORMAT_S8|AI_FMT_FLAG_IS_IO,
  NULL, NULL, 100, AI_STATIC)

/* Array#140 */
AI_ARRAY_OBJ_DECLARE(
  gemm_73_bias_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 1, AI_STATIC)

/* Array#141 */
AI_ARRAY_OBJ_DECLARE(
  gemm_65_bias_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 1, AI_STATIC)

/* Array#142 */
AI_ARRAY_OBJ_DECLARE(
  gemm_22_bias_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 1, AI_STATIC)

/* Array#143 */
AI_ARRAY_OBJ_DECLARE(
  gemm_14_bias_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 1, AI_STATIC)

/* Array#144 */
AI_ARRAY_OBJ_DECLARE(
  slice_108_gather_0_placeholder_array, AI_ARRAY_FORMAT_S32,
  NULL, NULL, 1, AI_STATIC)

/* Array#145 */
AI_ARRAY_OBJ_DECLARE(
  tfl_pseudo_qconst2_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 32, AI_STATIC)

/* Array#146 */
AI_ARRAY_OBJ_DECLARE(
  tfl_pseudo_qconst3_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 32, AI_STATIC)

/* Array#147 */
AI_ARRAY_OBJ_DECLARE(
  tfl_pseudo_qconst8_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 32, AI_STATIC)

/* Array#148 */
AI_ARRAY_OBJ_DECLARE(
  tfl_pseudo_qconst9_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 32, AI_STATIC)

/* Array#149 */
AI_ARRAY_OBJ_DECLARE(
  tfl_pseudo_qconst12_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 64, AI_STATIC)

/* Array#150 */
AI_ARRAY_OBJ_DECLARE(
  tfl_pseudo_qconst14_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 64, AI_STATIC)

/* Array#151 */
AI_ARRAY_OBJ_DECLARE(
  tfl_pseudo_qconst16_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 64, AI_STATIC)

/* Array#152 */
AI_ARRAY_OBJ_DECLARE(
  tfl_pseudo_qconst18_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 32, AI_STATIC)

/* Array#153 */
AI_ARRAY_OBJ_DECLARE(
  tfl_pseudo_qconst19_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 32, AI_STATIC)

/* Array#154 */
AI_ARRAY_OBJ_DECLARE(
  tfl_pseudo_qconst24_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 32, AI_STATIC)

/* Array#155 */
AI_ARRAY_OBJ_DECLARE(
  tfl_pseudo_qconst25_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 32, AI_STATIC)

/* Array#156 */
AI_ARRAY_OBJ_DECLARE(
  tfl_pseudo_qconst26_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 1, AI_STATIC)

/* Array#157 */
AI_ARRAY_OBJ_DECLARE(
  tfl_pseudo_qconst29_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 64, AI_STATIC)

/* Array#158 */
AI_ARRAY_OBJ_DECLARE(
  tfl_pseudo_qconst31_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 1, AI_STATIC)

/* Array#159 */
AI_ARRAY_OBJ_DECLARE(
  tfl_pseudo_qconst32_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 64, AI_STATIC)

/* Array#160 */
AI_ARRAY_OBJ_DECLARE(
  tfl_pseudo_qconst34_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 64, AI_STATIC)

/* Array#161 */
AI_ARRAY_OBJ_DECLARE(
  tfl_pseudo_qconst36_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 3200, AI_STATIC)

/* Array#162 */
AI_ARRAY_OBJ_DECLARE(
  arith_constant1_array, AI_ARRAY_FORMAT_S32,
  NULL, NULL, 1, AI_STATIC)

/* Array#163 */
AI_ARRAY_OBJ_DECLARE(
  arith_constant_array, AI_ARRAY_FORMAT_S32,
  NULL, NULL, 1, AI_STATIC)

/* Array#164 */
AI_ARRAY_OBJ_DECLARE(
  gemm_6_weights_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 2048, AI_STATIC)

/* Array#165 */
AI_ARRAY_OBJ_DECLARE(
  gemm_6_bias_array, AI_ARRAY_FORMAT_S32,
  NULL, NULL, 64, AI_STATIC)

/* Array#166 */
AI_ARRAY_OBJ_DECLARE(
  gemm_9_weights_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 2048, AI_STATIC)

/* Array#167 */
AI_ARRAY_OBJ_DECLARE(
  gemm_18_weights_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 2048, AI_STATIC)

/* Array#168 */
AI_ARRAY_OBJ_DECLARE(
  gemm_26_weights_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 2048, AI_STATIC)

/* Array#169 */
AI_ARRAY_OBJ_DECLARE(
  gemm_26_bias_array, AI_ARRAY_FORMAT_S32,
  NULL, NULL, 32, AI_STATIC)

/* Array#170 */
AI_ARRAY_OBJ_DECLARE(
  reduce_28_Mul_scale_array, AI_ARRAY_FORMAT_FLOAT,
  NULL, NULL, 1, AI_STATIC)

/* Array#171 */
AI_ARRAY_OBJ_DECLARE(
  reduce_28_Mul_bias_array, AI_ARRAY_FORMAT_FLOAT,
  NULL, NULL, 1, AI_STATIC)

/* Array#172 */
AI_ARRAY_OBJ_DECLARE(
  gemm_41_weights_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 2048, AI_STATIC)

/* Array#173 */
AI_ARRAY_OBJ_DECLARE(
  gemm_41_bias_array, AI_ARRAY_FORMAT_S32,
  NULL, NULL, 64, AI_STATIC)

/* Array#174 */
AI_ARRAY_OBJ_DECLARE(
  gemm_42_weights_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 2048, AI_STATIC)

/* Array#175 */
AI_ARRAY_OBJ_DECLARE(
  gemm_42_bias_array, AI_ARRAY_FORMAT_S32,
  NULL, NULL, 32, AI_STATIC)

/* Array#176 */
AI_ARRAY_OBJ_DECLARE(
  gemm_57_weights_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 2048, AI_STATIC)

/* Array#177 */
AI_ARRAY_OBJ_DECLARE(
  gemm_60_weights_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 2048, AI_STATIC)

/* Array#178 */
AI_ARRAY_OBJ_DECLARE(
  gemm_69_weights_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 2048, AI_STATIC)

/* Array#179 */
AI_ARRAY_OBJ_DECLARE(
  gemm_77_weights_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 2048, AI_STATIC)

/* Array#180 */
AI_ARRAY_OBJ_DECLARE(
  gemm_77_bias_array, AI_ARRAY_FORMAT_S32,
  NULL, NULL, 32, AI_STATIC)

/* Array#181 */
AI_ARRAY_OBJ_DECLARE(
  gemm_92_weights_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 2048, AI_STATIC)

/* Array#182 */
AI_ARRAY_OBJ_DECLARE(
  gemm_92_bias_array, AI_ARRAY_FORMAT_S32,
  NULL, NULL, 64, AI_STATIC)

/* Array#183 */
AI_ARRAY_OBJ_DECLARE(
  gemm_93_weights_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 2048, AI_STATIC)

/* Array#184 */
AI_ARRAY_OBJ_DECLARE(
  gemm_93_bias_array, AI_ARRAY_FORMAT_S32,
  NULL, NULL, 32, AI_STATIC)

/* Array#185 */
AI_ARRAY_OBJ_DECLARE(
  gemm_109_weights_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 3200, AI_STATIC)

/* Array#186 */
AI_ARRAY_OBJ_DECLARE(
  gemm_109_bias_array, AI_ARRAY_FORMAT_S32,
  NULL, NULL, 100, AI_STATIC)

/* Array#187 */
AI_ARRAY_OBJ_DECLARE(
  gemm_6_scratch0_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 768, AI_STATIC)

/* Array#188 */
AI_ARRAY_OBJ_DECLARE(
  gemm_9_scratch0_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 768, AI_STATIC)

/* Array#189 */
AI_ARRAY_OBJ_DECLARE(
  nl_17_scratch0_array, AI_ARRAY_FORMAT_S32,
  NULL, NULL, 256, AI_STATIC)

/* Array#190 */
AI_ARRAY_OBJ_DECLARE(
  gemm_18_scratch0_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 768, AI_STATIC)

/* Array#191 */
AI_ARRAY_OBJ_DECLARE(
  gemm_26_scratch0_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 576, AI_STATIC)

/* Array#192 */
AI_ARRAY_OBJ_DECLARE(
  gemm_41_scratch0_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 768, AI_STATIC)

/* Array#193 */
AI_ARRAY_OBJ_DECLARE(
  gemm_42_scratch0_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 576, AI_STATIC)

/* Array#194 */
AI_ARRAY_OBJ_DECLARE(
  gemm_57_scratch0_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 768, AI_STATIC)

/* Array#195 */
AI_ARRAY_OBJ_DECLARE(
  gemm_60_scratch0_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 768, AI_STATIC)

/* Array#196 */
AI_ARRAY_OBJ_DECLARE(
  nl_68_scratch0_array, AI_ARRAY_FORMAT_S32,
  NULL, NULL, 256, AI_STATIC)

/* Array#197 */
AI_ARRAY_OBJ_DECLARE(
  gemm_69_scratch0_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 768, AI_STATIC)

/* Array#198 */
AI_ARRAY_OBJ_DECLARE(
  gemm_77_scratch0_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 576, AI_STATIC)

/* Array#199 */
AI_ARRAY_OBJ_DECLARE(
  gemm_92_scratch0_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 768, AI_STATIC)

/* Array#200 */
AI_ARRAY_OBJ_DECLARE(
  gemm_93_scratch0_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 576, AI_STATIC)

/* Array#201 */
AI_ARRAY_OBJ_DECLARE(
  gemm_109_scratch0_array, AI_ARRAY_FORMAT_S16,
  NULL, NULL, 532, AI_STATIC)

/* Array#202 */
AI_ARRAY_OBJ_DECLARE(
  nl_110_scratch0_array, AI_ARRAY_FORMAT_S32,
  NULL, NULL, 256, AI_STATIC)

/**  Array metadata declarations section  *************************************/
/* Int quant #0 */
AI_INTQ_INFO_LIST_OBJ_DECLARE(conversion_31_output_array_intq, AI_STATIC_CONST,
  AI_BUFFER_META_FLAG_SCALE_FLOAT|AI_BUFFER_META_FLAG_ZEROPOINT_S8, 1,
  AI_PACK_INTQ_INFO(
    AI_PACK_INTQ_SCALE(9.43734630709514e-05f),
    AI_PACK_INTQ_ZP(3)))

/* Int quant #1 */
AI_INTQ_INFO_LIST_OBJ_DECLARE(conversion_47_output_array_intq, AI_STATIC_CONST,
  AI_BUFFER_META_FLAG_SCALE_FLOAT|AI_BUFFER_META_FLAG_ZEROPOINT_S8, 1,
  AI_PACK_INTQ_INFO(
    AI_PACK_INTQ_SCALE(0.0017724083736538887f),
    AI_PACK_INTQ_ZP(32)))

/* Int quant #2 */
AI_INTQ_INFO_LIST_OBJ_DECLARE(conversion_82_output_array_intq, AI_STATIC_CONST,
  AI_BUFFER_META_FLAG_SCALE_FLOAT|AI_BUFFER_META_FLAG_ZEROPOINT_S8, 1,
  AI_PACK_INTQ_INFO(
    AI_PACK_INTQ_SCALE(0.00048494519433006644f),
    AI_PACK_INTQ_ZP(91)))

/* Int quant #3 */
AI_INTQ_INFO_LIST_OBJ_DECLARE(conversion_98_output_array_intq, AI_STATIC_CONST,
  AI_BUFFER_META_FLAG_SCALE_FLOAT|AI_BUFFER_META_FLAG_ZEROPOINT_S8, 1,
  AI_PACK_INTQ_INFO(
    AI_PACK_INTQ_SCALE(0.002292204648256302f),
    AI_PACK_INTQ_ZP(21)))

/* Int quant #4 */
AI_INTQ_INFO_LIST_OBJ_DECLARE(eltwise_101_output_array_intq, AI_STATIC_CONST,
  AI_BUFFER_META_FLAG_SCALE_FLOAT|AI_BUFFER_META_FLAG_ZEROPOINT_S8, 1,
  AI_PACK_INTQ_INFO(
    AI_PACK_INTQ_SCALE(0.006051000207662582f),
    AI_PACK_INTQ_ZP(-128)))

/* Int quant #5 */
AI_INTQ_INFO_LIST_OBJ_DECLARE(eltwise_103_output_array_intq, AI_STATIC_CONST,
  AI_BUFFER_META_FLAG_SCALE_FLOAT|AI_BUFFER_META_FLAG_ZEROPOINT_S8, 1,
  AI_PACK_INTQ_INFO(
    AI_PACK_INTQ_SCALE(0.00794088002294302f),
    AI_PACK_INTQ_ZP(-128)))

/* Int quant #6 */
AI_INTQ_INFO_LIST_OBJ_DECLARE(eltwise_104_output_array_intq, AI_STATIC_CONST,
  AI_BUFFER_META_FLAG_SCALE_FLOAT|AI_BUFFER_META_FLAG_ZEROPOINT_S8, 1,
  AI_PACK_INTQ_INFO(
    AI_PACK_INTQ_SCALE(0.0035391456913203f),
    AI_PACK_INTQ_ZP(42)))

/* Int quant #7 */
AI_INTQ_INFO_LIST_OBJ_DECLARE(eltwise_105_output_array_intq, AI_STATIC_CONST,
  AI_BUFFER_META_FLAG_SCALE_FLOAT|AI_BUFFER_META_FLAG_ZEROPOINT_S8, 1,
  AI_PACK_INTQ_INFO(
    AI_PACK_INTQ_SCALE(0.0035391456913203f),
    AI_PACK_INTQ_ZP(42)))

/* Int quant #8 */
AI_INTQ_INFO_LIST_OBJ_DECLARE(eltwise_106_output_array_intq, AI_STATIC_CONST,
  AI_BUFFER_META_FLAG_SCALE_FLOAT|AI_BUFFER_META_FLAG_ZEROPOINT_S8, 1,
  AI_PACK_INTQ_INFO(
    AI_PACK_INTQ_SCALE(0.023837292566895485f),
    AI_PACK_INTQ_ZP(1)))

/* Int quant #9 */
AI_INTQ_INFO_LIST_OBJ_DECLARE(eltwise_107_output_array_intq, AI_STATIC_CONST,
  AI_BUFFER_META_FLAG_SCALE_FLOAT|AI_BUFFER_META_FLAG_ZEROPOINT_S8, 1,
  AI_PACK_INTQ_INFO(
    AI_PACK_INTQ_SCALE(0.02363693341612816f),
    AI_PACK_INTQ_ZP(0)))

/* Int quant #10 */
AI_INTQ_INFO_LIST_OBJ_DECLARE(eltwise_11_output_array_intq, AI_STATIC_CONST,
  AI_BUFFER_META_FLAG_SCALE_FLOAT|AI_BUFFER_META_FLAG_ZEROPOINT_S8, 1,
  AI_PACK_INTQ_INFO(
    AI_PACK_INTQ_SCALE(0.0008392884046770632f),
    AI_PACK_INTQ_ZP(-3)))

/* Int quant #11 */
AI_INTQ_INFO_LIST_OBJ_DECLARE(eltwise_15_output_array_intq, AI_STATIC_CONST,
  AI_BUFFER_META_FLAG_SCALE_FLOAT|AI_BUFFER_META_FLAG_ZEROPOINT_S8, 1,
  AI_PACK_INTQ_INFO(
    AI_PACK_INTQ_SCALE(4.268267366569489e-05f),
    AI_PACK_INTQ_ZP(13)))

/* Int quant #12 */
AI_INTQ_INFO_LIST_OBJ_DECLARE(eltwise_20_output_array_intq, AI_STATIC_CONST,
  AI_BUFFER_META_FLAG_SCALE_FLOAT|AI_BUFFER_META_FLAG_ZEROPOINT_S8, 1,
  AI_PACK_INTQ_INFO(
    AI_PACK_INTQ_SCALE(0.00032458879286423326f),
    AI_PACK_INTQ_ZP(2)))

/* Int quant #13 */
AI_INTQ_INFO_LIST_OBJ_DECLARE(eltwise_27_output_array_intq, AI_STATIC_CONST,
  AI_BUFFER_META_FLAG_SCALE_FLOAT|AI_BUFFER_META_FLAG_ZEROPOINT_S8, 1,
  AI_PACK_INTQ_INFO(
    AI_PACK_INTQ_SCALE(0.0007473289151675999f),
    AI_PACK_INTQ_ZP(0)))

/* Int quant #14 */
AI_INTQ_INFO_LIST_OBJ_DECLARE(eltwise_34_output_array_intq, AI_STATIC_CONST,
  AI_BUFFER_META_FLAG_SCALE_FLOAT|AI_BUFFER_META_FLAG_ZEROPOINT_S8, 1,
  AI_PACK_INTQ_INFO(
    AI_PACK_INTQ_SCALE(7.625754278706154e-06f),
    AI_PACK_INTQ_ZP(-128)))

/* Int quant #15 */
AI_INTQ_INFO_LIST_OBJ_DECLARE(eltwise_36_output_array_intq, AI_STATIC_CONST,
  AI_BUFFER_META_FLAG_SCALE_FLOAT|AI_BUFFER_META_FLAG_ZEROPOINT_S8, 1,
  AI_PACK_INTQ_INFO(
    AI_PACK_INTQ_SCALE(0.15061978995800018f),
    AI_PACK_INTQ_ZP(-128)))

/* Int quant #16 */
AI_INTQ_INFO_LIST_OBJ_DECLARE(eltwise_37_output_array_intq, AI_STATIC_CONST,
  AI_BUFFER_META_FLAG_SCALE_FLOAT|AI_BUFFER_META_FLAG_ZEROPOINT_S8, 1,
  AI_PACK_INTQ_INFO(
    AI_PACK_INTQ_SCALE(0.0028446344658732414f),
    AI_PACK_INTQ_ZP(21)))

/* Int quant #17 */
AI_INTQ_INFO_LIST_OBJ_DECLARE(eltwise_38_output_array_intq, AI_STATIC_CONST,
  AI_BUFFER_META_FLAG_SCALE_FLOAT|AI_BUFFER_META_FLAG_ZEROPOINT_S8, 1,
  AI_PACK_INTQ_INFO(
    AI_PACK_INTQ_SCALE(0.0028419997543096542f),
    AI_PACK_INTQ_ZP(21)))

/* Int quant #18 */
AI_INTQ_INFO_LIST_OBJ_DECLARE(eltwise_39_output_array_intq, AI_STATIC_CONST,
  AI_BUFFER_META_FLAG_SCALE_FLOAT|AI_BUFFER_META_FLAG_ZEROPOINT_S8, 1,
  AI_PACK_INTQ_INFO(
    AI_PACK_INTQ_SCALE(0.0226938184350729f),
    AI_PACK_INTQ_ZP(2)))

/* Int quant #19 */
AI_INTQ_INFO_LIST_OBJ_DECLARE(eltwise_40_output_array_intq, AI_STATIC_CONST,
  AI_BUFFER_META_FLAG_SCALE_FLOAT|AI_BUFFER_META_FLAG_ZEROPOINT_S8, 1,
  AI_PACK_INTQ_INFO(
    AI_PACK_INTQ_SCALE(0.022325310856103897f),
    AI_PACK_INTQ_ZP(0)))

/* Int quant #20 */
AI_INTQ_INFO_LIST_OBJ_DECLARE(eltwise_43_output_array_intq, AI_STATIC_CONST,
  AI_BUFFER_META_FLAG_SCALE_FLOAT|AI_BUFFER_META_FLAG_ZEROPOINT_S8, 1,
  AI_PACK_INTQ_INFO(
    AI_PACK_INTQ_SCALE(0.028026064857840538f),
    AI_PACK_INTQ_ZP(-12)))

/* Int quant #21 */
AI_INTQ_INFO_LIST_OBJ_DECLARE(eltwise_50_output_array_intq, AI_STATIC_CONST,
  AI_BUFFER_META_FLAG_SCALE_FLOAT|AI_BUFFER_META_FLAG_ZEROPOINT_S8, 1,
  AI_PACK_INTQ_INFO(
    AI_PACK_INTQ_SCALE(0.007801087573170662f),
    AI_PACK_INTQ_ZP(-128)))

/* Int quant #22 */
AI_INTQ_INFO_LIST_OBJ_DECLARE(eltwise_52_output_array_intq, AI_STATIC_CONST,
  AI_BUFFER_META_FLAG_SCALE_FLOAT|AI_BUFFER_META_FLAG_ZEROPOINT_S8, 1,
  AI_PACK_INTQ_INFO(
    AI_PACK_INTQ_SCALE(0.004091281443834305f),
    AI_PACK_INTQ_ZP(-128)))

/* Int quant #23 */
AI_INTQ_INFO_LIST_OBJ_DECLARE(eltwise_53_output_array_intq, AI_STATIC_CONST,
  AI_BUFFER_META_FLAG_SCALE_FLOAT|AI_BUFFER_META_FLAG_ZEROPOINT_S8, 1,
  AI_PACK_INTQ_INFO(
    AI_PACK_INTQ_SCALE(0.001724156318232417f),
    AI_PACK_INTQ_ZP(17)))

/* Int quant #24 */
AI_INTQ_INFO_LIST_OBJ_DECLARE(eltwise_54_output_array_intq, AI_STATIC_CONST,
  AI_BUFFER_META_FLAG_SCALE_FLOAT|AI_BUFFER_META_FLAG_ZEROPOINT_S8, 1,
  AI_PACK_INTQ_INFO(
    AI_PACK_INTQ_SCALE(0.001724156318232417f),
    AI_PACK_INTQ_ZP(17)))

/* Int quant #25 */
AI_INTQ_INFO_LIST_OBJ_DECLARE(eltwise_55_output_array_intq, AI_STATIC_CONST,
  AI_BUFFER_META_FLAG_SCALE_FLOAT|AI_BUFFER_META_FLAG_ZEROPOINT_S8, 1,
  AI_PACK_INTQ_INFO(
    AI_PACK_INTQ_SCALE(0.024729808792471886f),
    AI_PACK_INTQ_ZP(-14)))

/* Int quant #26 */
AI_INTQ_INFO_LIST_OBJ_DECLARE(eltwise_56_output_array_intq, AI_STATIC_CONST,
  AI_BUFFER_META_FLAG_SCALE_FLOAT|AI_BUFFER_META_FLAG_ZEROPOINT_S8, 1,
  AI_PACK_INTQ_INFO(
    AI_PACK_INTQ_SCALE(0.024021077901124954f),
    AI_PACK_INTQ_ZP(-10)))

/* Int quant #27 */
AI_INTQ_INFO_LIST_OBJ_DECLARE(eltwise_59_output_array_intq, AI_STATIC_CONST,
  AI_BUFFER_META_FLAG_SCALE_FLOAT|AI_BUFFER_META_FLAG_ZEROPOINT_S8, 1,
  AI_PACK_INTQ_INFO(
    AI_PACK_INTQ_SCALE(0.012072890065610409f),
    AI_PACK_INTQ_ZP(-17)))

/* Int quant #28 */
AI_INTQ_INFO_LIST_OBJ_DECLARE(eltwise_62_output_array_intq, AI_STATIC_CONST,
  AI_BUFFER_META_FLAG_SCALE_FLOAT|AI_BUFFER_META_FLAG_ZEROPOINT_S8, 1,
  AI_PACK_INTQ_INFO(
    AI_PACK_INTQ_SCALE(0.0158762875944376f),
    AI_PACK_INTQ_ZP(1)))

/* Int quant #29 */
AI_INTQ_INFO_LIST_OBJ_DECLARE(eltwise_66_output_array_intq, AI_STATIC_CONST,
  AI_BUFFER_META_FLAG_SCALE_FLOAT|AI_BUFFER_META_FLAG_ZEROPOINT_S8, 1,
  AI_PACK_INTQ_INFO(
    AI_PACK_INTQ_SCALE(0.029422642663121223f),
    AI_PACK_INTQ_ZP(-16)))

/* Int quant #30 */
AI_INTQ_INFO_LIST_OBJ_DECLARE(eltwise_71_output_array_intq, AI_STATIC_CONST,
  AI_BUFFER_META_FLAG_SCALE_FLOAT|AI_BUFFER_META_FLAG_ZEROPOINT_S8, 1,
  AI_PACK_INTQ_INFO(
    AI_PACK_INTQ_SCALE(0.00822153128683567f),
    AI_PACK_INTQ_ZP(10)))

/* Int quant #31 */
AI_INTQ_INFO_LIST_OBJ_DECLARE(eltwise_78_output_array_intq, AI_STATIC_CONST,
  AI_BUFFER_META_FLAG_SCALE_FLOAT|AI_BUFFER_META_FLAG_ZEROPOINT_S8, 1,
  AI_PACK_INTQ_INFO(
    AI_PACK_INTQ_SCALE(0.02476748637855053f),
    AI_PACK_INTQ_ZP(-8)))

/* Int quant #32 */
AI_INTQ_INFO_LIST_OBJ_DECLARE(eltwise_85_output_array_intq, AI_STATIC_CONST,
  AI_BUFFER_META_FLAG_SCALE_FLOAT|AI_BUFFER_META_FLAG_ZEROPOINT_S8, 1,
  AI_PACK_INTQ_INFO(
    AI_PACK_INTQ_SCALE(0.0057745156809687614f),
    AI_PACK_INTQ_ZP(-128)))

/* Int quant #33 */
AI_INTQ_INFO_LIST_OBJ_DECLARE(eltwise_87_output_array_intq, AI_STATIC_CONST,
  AI_BUFFER_META_FLAG_SCALE_FLOAT|AI_BUFFER_META_FLAG_ZEROPOINT_S8, 1,
  AI_PACK_INTQ_INFO(
    AI_PACK_INTQ_SCALE(0.004336351994425058f),
    AI_PACK_INTQ_ZP(-128)))

/* Int quant #34 */
AI_INTQ_INFO_LIST_OBJ_DECLARE(eltwise_88_output_array_intq, AI_STATIC_CONST,
  AI_BUFFER_META_FLAG_SCALE_FLOAT|AI_BUFFER_META_FLAG_ZEROPOINT_S8, 1,
  AI_PACK_INTQ_INFO(
    AI_PACK_INTQ_SCALE(0.0006154536968097091f),
    AI_PACK_INTQ_ZP(68)))

/* Int quant #35 */
AI_INTQ_INFO_LIST_OBJ_DECLARE(eltwise_89_output_array_intq, AI_STATIC_CONST,
  AI_BUFFER_META_FLAG_SCALE_FLOAT|AI_BUFFER_META_FLAG_ZEROPOINT_S8, 1,
  AI_PACK_INTQ_INFO(
    AI_PACK_INTQ_SCALE(0.0006154536968097091f),
    AI_PACK_INTQ_ZP(68)))

/* Int quant #36 */
AI_INTQ_INFO_LIST_OBJ_DECLARE(eltwise_8_output_array_intq, AI_STATIC_CONST,
  AI_BUFFER_META_FLAG_SCALE_FLOAT|AI_BUFFER_META_FLAG_ZEROPOINT_S8, 1,
  AI_PACK_INTQ_INFO(
    AI_PACK_INTQ_SCALE(0.0002859008382074535f),
    AI_PACK_INTQ_ZP(1)))

/* Int quant #37 */
AI_INTQ_INFO_LIST_OBJ_DECLARE(eltwise_90_output_array_intq, AI_STATIC_CONST,
  AI_BUFFER_META_FLAG_SCALE_FLOAT|AI_BUFFER_META_FLAG_ZEROPOINT_S8, 1,
  AI_PACK_INTQ_INFO(
    AI_PACK_INTQ_SCALE(0.022837216034531593f),
    AI_PACK_INTQ_ZP(-7)))

/* Int quant #38 */
AI_INTQ_INFO_LIST_OBJ_DECLARE(eltwise_91_output_array_intq, AI_STATIC_CONST,
  AI_BUFFER_META_FLAG_SCALE_FLOAT|AI_BUFFER_META_FLAG_ZEROPOINT_S8, 1,
  AI_PACK_INTQ_INFO(
    AI_PACK_INTQ_SCALE(0.02270142361521721f),
    AI_PACK_INTQ_ZP(-6)))

/* Int quant #39 */
AI_INTQ_INFO_LIST_OBJ_DECLARE(eltwise_94_output_array_intq, AI_STATIC_CONST,
  AI_BUFFER_META_FLAG_SCALE_FLOAT|AI_BUFFER_META_FLAG_ZEROPOINT_S8, 1,
  AI_PACK_INTQ_INFO(
    AI_PACK_INTQ_SCALE(0.02447556145489216f),
    AI_PACK_INTQ_ZP(-9)))

/* Int quant #40 */
AI_INTQ_INFO_LIST_OBJ_DECLARE(gather_5_output_array_intq, AI_STATIC_CONST,
  AI_BUFFER_META_FLAG_SCALE_FLOAT|AI_BUFFER_META_FLAG_ZEROPOINT_S8, 1,
  AI_PACK_INTQ_INFO(
    AI_PACK_INTQ_SCALE(0.0006975951255299151f),
    AI_PACK_INTQ_ZP(14)))

/* Int quant #41 */
AI_INTQ_INFO_LIST_OBJ_DECLARE(gemm_109_output_array_intq, AI_STATIC_CONST,
  AI_BUFFER_META_FLAG_SCALE_FLOAT|AI_BUFFER_META_FLAG_ZEROPOINT_S8, 1,
  AI_PACK_INTQ_INFO(
    AI_PACK_INTQ_SCALE(0.03628581762313843f),
    AI_PACK_INTQ_ZP(-39)))

/* Int quant #42 */
AI_INTQ_INFO_LIST_OBJ_DECLARE(gemm_109_weights_array_intq, AI_STATIC_CONST,
  AI_BUFFER_META_FLAG_SCALE_FLOAT|AI_BUFFER_META_FLAG_ZEROPOINT_S8, 100,
  AI_PACK_INTQ_INFO(
    AI_PACK_INTQ_SCALE(0.0020462835673242807f, 0.0019279052503407001f, 0.0021610581316053867f, 0.0021009210031479597f, 0.002121652476489544f, 0.0020951482001692057f, 0.002138604177162051f, 0.0019483848009258509f, 0.0020081561524420977f, 0.001981902401894331f, 0.0018637714674696326f, 0.0019164790865033865f, 0.0021353515330702066f, 0.0019318417180329561f, 0.002076056320220232f, 0.0021149928215891123f, 0.00181094603613019f, 0.0019228891469538212f, 0.0020204067695885897f, 0.0019054666627198458f, 0.0021233558654785156f, 0.001840936136431992f, 0.00204604328610003f, 0.0019529560813680291f, 0.0019247446907684207f, 0.0019884021021425724f, 0.0020559816621243954f, 0.002095513278618455f, 0.0019598067738115788f, 0.002190966159105301f, 0.0020178339909762144f, 0.002140483818948269f, 0.002109591383486986f, 0.0019367738859727979f, 0.0022790017537772655f, 0.0018924027681350708f, 0.0019121146760880947f, 0.0019170921295881271f, 0.0021637100726366043f, 0.0020472006872296333f, 0.002103942446410656f, 0.001992502948269248f, 0.0018886898178607225f, 0.0020638378337025642f, 0.002073200885206461f, 0.0017855371115729213f, 0.002044724766165018f, 0.0021099415607750416f, 0.0018005204619839787f, 0.0020651817321777344f, 0.0021944530308246613f, 0.002039468614384532f, 0.002211397746577859f, 0.002083413302898407f, 0.0017651822417974472f, 0.0018653717124834657f, 0.001742626540362835f, 0.0019242456182837486f, 0.0021255486644804478f, 0.0021495006512850523f, 0.0019025449873879552f, 0.00201562256552279f, 0.0016500994097441435f, 0.0014250045642256737f, 0.002103036269545555f, 0.001986423274502158f, 0.0019991041626781225f, 0.002106137340888381f, 0.0021499190479516983f, 0.002140446798875928f, 0.001687766402028501f, 0.0019944310188293457f, 0.0020812349393963814f, 0.0020578799303621054f, 0.00179976224899292f, 0.002023864770308137f, 0.002106056082993746f, 0.002353798598051071f, 0.002058067824691534f, 0.0020841537043452263f, 0.0019591704476624727f, 0.0017506403382867575f, 0.0021141860634088516f, 0.002191841369494796f, 0.002077652607113123f, 0.0021576948929578066f, 0.0020064779091626406f, 0.00195673038251698f, 0.002121823839843273f, 0.0019544248934835196f, 0.0019993740133941174f, 0.0018751771422103047f, 0.002049229806289077f, 0.00216941861435771f, 0.0020677403081208467f, 0.0021857095416635275f, 0.0021227726247161627f, 0.0020765105728060007f, 0.001894099754281342f, 0.001998855033889413f),
    AI_PACK_INTQ_ZP(0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0)))

/* Int quant #43 */
AI_INTQ_INFO_LIST_OBJ_DECLARE(gemm_14_0_0_eltwise_15_conversion_output_array_intq, AI_STATIC_CONST,
  AI_BUFFER_META_FLAG_SCALE_FLOAT|AI_BUFFER_META_FLAG_ZEROPOINT_S8, 1,
  AI_PACK_INTQ_INFO(
    AI_PACK_INTQ_SCALE(0.0002414496848359704f),
    AI_PACK_INTQ_ZP(13)))

/* Int quant #44 */
AI_INTQ_INFO_LIST_OBJ_DECLARE(gemm_14_bias_array_intq, AI_STATIC_CONST,
  AI_BUFFER_META_FLAG_SCALE_FLOAT|AI_BUFFER_META_FLAG_ZEROPOINT_S8, 1,
  AI_PACK_INTQ_INFO(
    AI_PACK_INTQ_SCALE(0.0002414496848359704f),
    AI_PACK_INTQ_ZP(13)))

/* Int quant #45 */
AI_INTQ_INFO_LIST_OBJ_DECLARE(gemm_18_output_array_intq, AI_STATIC_CONST,
  AI_BUFFER_META_FLAG_SCALE_FLOAT|AI_BUFFER_META_FLAG_ZEROPOINT_S8, 1,
  AI_PACK_INTQ_INFO(
    AI_PACK_INTQ_SCALE(0.00023171571956481785f),
    AI_PACK_INTQ_ZP(-1)))

/* Int quant #46 */
AI_INTQ_INFO_LIST_OBJ_DECLARE(gemm_18_weights_array_intq, AI_STATIC_CONST,
  AI_BUFFER_META_FLAG_SCALE_FLOAT|AI_BUFFER_META_FLAG_ZEROPOINT_S8, 64,
  AI_PACK_INTQ_INFO(
    AI_PACK_INTQ_SCALE(0.0006128902896307409f, 0.0006952795665711164f, 0.0006770611507818103f, 0.0006517405272461474f, 0.0007161161047406495f, 0.0005459108506329358f, 0.0007741423905827105f, 0.000670421461109072f, 0.0007116163615137339f, 0.0007062370423227549f, 0.0008303903159685433f, 0.0006542682531289756f, 0.0007495563477277756f, 0.0007678658002987504f, 0.000645867025014013f, 0.0006869409116916358f, 0.0007486210088245571f, 0.0006837063701823354f, 0.0008348789997398853f, 0.0007086701225489378f, 0.000734439876396209f, 0.0006099718157202005f, 0.0007444190559908748f, 0.0006859198329038918f, 0.0006916702841408551f, 0.000818793079815805f, 0.0008419639198109508f, 0.0006134839495643973f, 0.0008197571733035147f, 0.0006968569359742105f, 0.0007325433543883264f, 0.0005566339823417366f, 0.0006633055745624006f, 0.000721281161531806f, 0.0007476803730241954f, 0.0007975481566973031f, 0.0006855904357507825f, 0.000604195345658809f, 0.0007436878513544798f, 0.0007566663553006947f, 0.0006595259183086455f, 0.0007500151987187564f, 0.0006881035515107214f, 0.0007242064457386732f, 0.0006478334544226527f, 0.0006013544625602663f, 0.0005864659906364977f, 0.0007596781360916793f, 0.0008111763745546341f, 0.0007287826156243682f, 0.0008955119992606342f, 0.0006250065052881837f, 0.0006099666352383792f, 0.000610837247222662f, 0.0007463918882422149f, 0.0007326629711315036f, 0.0005878839874640107f, 0.0006111020920798182f, 0.0005925429868511856f, 0.0005973799852654338f, 0.0006409636116586626f, 0.0007135235355235636f, 0.000813959282822907f, 0.0006493112305179238f),
    AI_PACK_INTQ_ZP(0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0)))

/* Int quant #47 */
AI_INTQ_INFO_LIST_OBJ_DECLARE(gemm_22_0_0_transpose_24_conversion_output_array_intq, AI_STATIC_CONST,
  AI_BUFFER_META_FLAG_SCALE_FLOAT|AI_BUFFER_META_FLAG_ZEROPOINT_S8, 1,
  AI_PACK_INTQ_INFO(
    AI_PACK_INTQ_SCALE(0.0002066252927761525f),
    AI_PACK_INTQ_ZP(19)))

/* Int quant #48 */
AI_INTQ_INFO_LIST_OBJ_DECLARE(gemm_22_bias_array_intq, AI_STATIC_CONST,
  AI_BUFFER_META_FLAG_SCALE_FLOAT|AI_BUFFER_META_FLAG_ZEROPOINT_S8, 1,
  AI_PACK_INTQ_INFO(
    AI_PACK_INTQ_SCALE(0.0002066252927761525f),
    AI_PACK_INTQ_ZP(19)))

/* Int quant #49 */
AI_INTQ_INFO_LIST_OBJ_DECLARE(gemm_26_output_array_intq, AI_STATIC_CONST,
  AI_BUFFER_META_FLAG_SCALE_FLOAT|AI_BUFFER_META_FLAG_ZEROPOINT_S8, 1,
  AI_PACK_INTQ_INFO(
    AI_PACK_INTQ_SCALE(0.0007473289151675999f),
    AI_PACK_INTQ_ZP(0)))

/* Int quant #50 */
AI_INTQ_INFO_LIST_OBJ_DECLARE(gemm_26_weights_array_intq, AI_STATIC_CONST,
  AI_BUFFER_META_FLAG_SCALE_FLOAT|AI_BUFFER_META_FLAG_ZEROPOINT_S8, 32,
  AI_PACK_INTQ_INFO(
    AI_PACK_INTQ_SCALE(0.0017835762118920684f, 0.0017351373098790646f, 0.0016959304921329021f, 0.0019358053104951978f, 0.0018249093554913998f, 0.0017213377868756652f, 0.00180388567969203f, 0.0018625494558364153f, 0.001722307875752449f, 0.0018721523229032755f, 0.0019619178492575884f, 0.001655412488617003f, 0.0016037087189033628f, 0.001653519575484097f, 0.001808659639209509f, 0.001717958482913673f, 0.0016903107753023505f, 0.0018444594461470842f, 0.0019271901110187173f, 0.0017663470935076475f, 0.0016984549583867192f, 0.001898537389934063f, 0.0017801031935960054f, 0.0018196525052189827f, 0.001873212167993188f, 0.0019619199447333813f, 0.0016809480730444193f, 0.0019083790248259902f, 0.0016320478171110153f, 0.0017598862759768963f, 0.0017407394479960203f, 0.0016798048745840788f),
    AI_PACK_INTQ_ZP(0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0)))

/* Int quant #51 */
AI_INTQ_INFO_LIST_OBJ_DECLARE(gemm_41_output_array_intq, AI_STATIC_CONST,
  AI_BUFFER_META_FLAG_SCALE_FLOAT|AI_BUFFER_META_FLAG_ZEROPOINT_S8, 1,
  AI_PACK_INTQ_INFO(
    AI_PACK_INTQ_SCALE(0.010796698741614819f),
    AI_PACK_INTQ_ZP(-128)))

/* Int quant #52 */
AI_INTQ_INFO_LIST_OBJ_DECLARE(gemm_41_weights_array_intq, AI_STATIC_CONST,
  AI_BUFFER_META_FLAG_SCALE_FLOAT|AI_BUFFER_META_FLAG_ZEROPOINT_S8, 64,
  AI_PACK_INTQ_INFO(
    AI_PACK_INTQ_SCALE(0.0018594471039250493f, 0.001771584153175354f, 0.002142243552953005f, 0.002094976371154189f, 0.0019362422171980143f, 0.00200592796318233f, 0.002011969918385148f, 0.0017193853855133057f, 0.0020987088792026043f, 0.002065855311229825f, 0.00189595902338624f, 0.0019822351168841124f, 0.0019260923145338893f, 0.0019112948793917894f, 0.0020728721283376217f, 0.0019769177306443453f, 0.0022120990324765444f, 0.0018263637321069837f, 0.0017793042352423072f, 0.0018494195537641644f, 0.0021986777428537607f, 0.0022506816312670708f, 0.002120631281286478f, 0.0020776200108230114f, 0.001959224697202444f, 0.0017512893537059426f, 0.0020078113302588463f, 0.0017064617713913321f, 0.0020851970184594393f, 0.002005401998758316f, 0.0020884277764707804f, 0.0018729012226685882f, 0.0020084877032786608f, 0.0019451479893177748f, 0.0021171183325350285f, 0.001996874576434493f, 0.0018364636925980449f, 0.0019887969829142094f, 0.002158102113753557f, 0.0018332605250179768f, 0.0020750120747834444f, 0.002117543714120984f, 0.001825247542001307f, 0.00199479260481894f, 0.002100928220897913f, 0.0019757449626922607f, 0.0017585244495421648f, 0.0019402827601879835f, 0.0019997258204966784f, 0.0021973256953060627f, 0.0019050567643716931f, 0.0019527823897078633f, 0.0019446068909019232f, 0.002127925166860223f, 0.0020084029529243708f, 0.001864035613834858f, 0.001964726485311985f, 0.0022568493150174618f, 0.002018050290644169f, 0.0019382506143301725f, 0.002020478481426835f, 0.0021819176618009806f, 0.0018692701123654842f, 0.0020605255849659443f),
    AI_PACK_INTQ_ZP(0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0)))

/* Int quant #53 */
AI_INTQ_INFO_LIST_OBJ_DECLARE(gemm_42_output_array_intq, AI_STATIC_CONST,
  AI_BUFFER_META_FLAG_SCALE_FLOAT|AI_BUFFER_META_FLAG_ZEROPOINT_S8, 1,
  AI_PACK_INTQ_INFO(
    AI_PACK_INTQ_SCALE(0.028026064857840538f),
    AI_PACK_INTQ_ZP(-12)))

/* Int quant #54 */
AI_INTQ_INFO_LIST_OBJ_DECLARE(gemm_42_weights_array_intq, AI_STATIC_CONST,
  AI_BUFFER_META_FLAG_SCALE_FLOAT|AI_BUFFER_META_FLAG_ZEROPOINT_S8, 32,
  AI_PACK_INTQ_INFO(
    AI_PACK_INTQ_SCALE(0.00212364480830729f, 0.002100834157317877f, 0.002123909303918481f, 0.0021679203491657972f, 0.0022930235136300325f, 0.0020098162349313498f, 0.0021710728760808706f, 0.0020409515127539635f, 0.0021237845066934824f, 0.0021400158293545246f, 0.001943071954883635f, 0.002130058826878667f, 0.0019688261672854424f, 0.0021902681328356266f, 0.0020126274321228266f, 0.0020667093340307474f, 0.0020255499985069036f, 0.0020309663377702236f, 0.0020664785988628864f, 0.002168356440961361f, 0.0019992534071207047f, 0.002092141192406416f, 0.0020571972709149122f, 0.0019925350788980722f, 0.0020672143436968327f, 0.002097353572025895f, 0.00201790826395154f, 0.0020286799408495426f, 0.002066392917186022f, 0.002132527530193329f, 0.0019759698770940304f, 0.0019414190901443362f),
    AI_PACK_INTQ_ZP(0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0)))

/* Int quant #55 */
AI_INTQ_INFO_LIST_OBJ_DECLARE(gemm_57_output_array_intq, AI_STATIC_CONST,
  AI_BUFFER_META_FLAG_SCALE_FLOAT|AI_BUFFER_META_FLAG_ZEROPOINT_S8, 1,
  AI_PACK_INTQ_INFO(
    AI_PACK_INTQ_SCALE(0.012072902172803879f),
    AI_PACK_INTQ_ZP(-17)))

/* Int quant #56 */
AI_INTQ_INFO_LIST_OBJ_DECLARE(gemm_57_weights_array_intq, AI_STATIC_CONST,
  AI_BUFFER_META_FLAG_SCALE_FLOAT|AI_BUFFER_META_FLAG_ZEROPOINT_S8, 64,
  AI_PACK_INTQ_INFO(
    AI_PACK_INTQ_SCALE(0.0010137330973520875f, 0.001006300444714725f, 0.0007609191234223545f, 0.0012159125180914998f, 0.0010310494108125567f, 0.000793283514212817f, 0.000921360042411834f, 0.0011002604151144624f, 0.0009862013394013047f, 0.0009082896285690367f, 0.000811241683550179f, 0.0007811611867509782f, 0.001025170786306262f, 0.0010461864294484258f, 0.0008587023476138711f, 0.0009769690223038197f, 0.001106096082367003f, 0.0009329603635706007f, 0.0008397995261475444f, 0.0009742210968397558f, 0.0009799071121960878f, 0.0008116129320114851f, 0.000879325089044869f, 0.0007610247703269124f, 0.0011773513397201896f, 0.0007832772098481655f, 0.0008517271489836276f, 0.0009328867308795452f, 0.001059034955687821f, 0.0011460615787655115f, 0.0010823322227224708f, 0.0010175262577831745f, 0.0009072746033780277f, 0.0010603867704048753f, 0.0010544639080762863f, 0.0011188046773895621f, 0.0008750716806389391f, 0.0011210273951292038f, 0.0009515137644484639f, 0.0009529280941933393f, 0.0007638474926352501f, 0.0011938157258555293f, 0.0008651116513647139f, 0.0009556020959280431f, 0.0008738071192055941f, 0.0008088697795756161f, 0.0010489977430552244f, 0.0013698546681553125f, 0.0009494076948612928f, 0.0009655503672547638f, 0.0009920186130329967f, 0.0011815610341727734f, 0.0011324374936521053f, 0.0009245895780622959f, 0.0012410582276061177f, 0.0009399628615938127f, 0.000988135812804103f, 0.00095651566516608f, 0.0011729050893336535f, 0.0007630269974470139f, 0.001267644576728344f, 0.0011093050707131624f, 0.0009868431370705366f, 0.0011750655248761177f),
    AI_PACK_INTQ_ZP(0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0)))

/* Int quant #57 */
AI_INTQ_INFO_LIST_OBJ_DECLARE(gemm_60_output_array_intq, AI_STATIC_CONST,
  AI_BUFFER_META_FLAG_SCALE_FLOAT|AI_BUFFER_META_FLAG_ZEROPOINT_S8, 1,
  AI_PACK_INTQ_INFO(
    AI_PACK_INTQ_SCALE(0.015430402010679245f),
    AI_PACK_INTQ_ZP(2)))

/* Int quant #58 */
AI_INTQ_INFO_LIST_OBJ_DECLARE(gemm_60_weights_array_intq, AI_STATIC_CONST,
  AI_BUFFER_META_FLAG_SCALE_FLOAT|AI_BUFFER_META_FLAG_ZEROPOINT_S8, 64,
  AI_PACK_INTQ_INFO(
    AI_PACK_INTQ_SCALE(0.0008973199292086065f, 0.0012413895456120372f, 0.0009619322954677045f, 0.0011921561090275645f, 0.0010369934607297182f, 0.0009750222670845687f, 0.0007943584932945669f, 0.0008744123042561114f, 0.0010380327003076673f, 0.0009161808993667364f, 0.0008458058000542223f, 0.000789604673627764f, 0.0010614815400913358f, 0.0009883969323709607f, 0.0008167558116838336f, 0.0008340793428942561f, 0.0010674557415768504f, 0.0010852365521714091f, 0.0010071375872939825f, 0.0008319045882672071f, 0.0009151853737421334f, 0.0008907435112632811f, 0.0008031479665078223f, 0.0008642435423098505f, 0.0012104861671105027f, 0.0007639261311851442f, 0.0008072967757470906f, 0.0009893818059936166f, 0.0008059450192376971f, 0.0009925460908561945f, 0.0010788970394060016f, 0.0006733816117048264f, 0.0006925222114659846f, 0.0008748687687329948f, 0.0008631733362562954f, 0.0009833126096054912f, 0.0010153381153941154f, 0.0010256576351821423f, 0.0008624266483820975f, 0.0007721500005573034f, 0.0009261821396648884f, 0.0009751834440976381f, 0.0007962689269334078f, 0.0009724615374580026f, 0.0007849095854908228f, 0.000757258792873472f, 0.0010498542105779052f, 0.0011691777035593987f, 0.0010031197452917695f, 0.0010392008116468787f, 0.0011828794376924634f, 0.0010946925031021237f, 0.0008975614327937365f, 0.0010154600022360682f, 0.0011212440440431237f, 0.0009280886151827872f, 0.0008280297042801976f, 0.0011234455741941929f, 0.00076864572474733f, 0.0008749350090511143f, 0.001348146703094244f, 0.0011228452203795314f, 0.0009376642410643399f, 0.0009355936199426651f),
    AI_PACK_INTQ_ZP(0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0)))

/* Int quant #59 */
AI_INTQ_INFO_LIST_OBJ_DECLARE(gemm_65_0_0_eltwise_66_conversion_output_array_intq, AI_STATIC_CONST,
  AI_BUFFER_META_FLAG_SCALE_FLOAT|AI_BUFFER_META_FLAG_ZEROPOINT_S8, 1,
  AI_PACK_INTQ_INFO(
    AI_PACK_INTQ_SCALE(0.16643960773944855f),
    AI_PACK_INTQ_ZP(-16)))

/* Int quant #60 */
AI_INTQ_INFO_LIST_OBJ_DECLARE(gemm_65_bias_array_intq, AI_STATIC_CONST,
  AI_BUFFER_META_FLAG_SCALE_FLOAT|AI_BUFFER_META_FLAG_ZEROPOINT_S8, 1,
  AI_PACK_INTQ_INFO(
    AI_PACK_INTQ_SCALE(0.16643960773944855f),
    AI_PACK_INTQ_ZP(-16)))

/* Int quant #61 */
AI_INTQ_INFO_LIST_OBJ_DECLARE(gemm_69_output_array_intq, AI_STATIC_CONST,
  AI_BUFFER_META_FLAG_SCALE_FLOAT|AI_BUFFER_META_FLAG_ZEROPOINT_S8, 1,
  AI_PACK_INTQ_INFO(
    AI_PACK_INTQ_SCALE(0.008182018995285034f),
    AI_PACK_INTQ_ZP(9)))

/* Int quant #62 */
AI_INTQ_INFO_LIST_OBJ_DECLARE(gemm_69_weights_array_intq, AI_STATIC_CONST,
  AI_BUFFER_META_FLAG_SCALE_FLOAT|AI_BUFFER_META_FLAG_ZEROPOINT_S8, 64,
  AI_PACK_INTQ_INFO(
    AI_PACK_INTQ_SCALE(0.0008538991678506136f, 0.0006681947270408273f, 0.000792880542576313f, 0.000744758581276983f, 0.0010021165944635868f, 0.0008164336904883385f, 0.0010963267413899302f, 0.0006700411904603243f, 0.000731282401829958f, 0.0008212272659875453f, 0.0008822816307656467f, 0.0006542750052176416f, 0.0007630555774085224f, 0.0006087715155445039f, 0.00082838733214885f, 0.000617393699940294f, 0.0007271116483025253f, 0.0007572481990791857f, 0.0007042435463517904f, 0.0007626193109899759f, 0.0008570593199692667f, 0.0006053420947864652f, 0.0006863359594717622f, 0.0007497244514524937f, 0.0006394356023520231f, 0.0009879244025796652f, 0.000641393824480474f, 0.00067558215232566f, 0.0005502323620021343f, 0.0007143169059418142f, 0.0008037259103730321f, 0.000727233593352139f, 0.0006834186497144401f, 0.0007496500620618463f, 0.0008552101207897067f, 0.0007525414112024009f, 0.0007705171592533588f, 0.0009590729605406523f, 0.0006273978506214917f, 0.0007693739025853574f, 0.0008482315461151302f, 0.000738056842237711f, 0.0007158976513892412f, 0.0007696705288253725f, 0.0007160360109992325f, 0.0006147841922938824f, 0.0006374458316713572f, 0.0007986499695107341f, 0.0009191305725835264f, 0.0006811332423239946f, 0.0006372010102495551f, 0.0009497022838331759f, 0.0007026081439107656f, 0.0007542013772763312f, 0.0009263224201276898f, 0.0006815483793616295f, 0.0006764647550880909f, 0.0006952560506761074f, 0.000862392655108124f, 0.000697367126122117f, 0.0009480518056079745f, 0.00103960616979748f, 0.000739355047699064f, 0.0009576074662618339f),
    AI_PACK_INTQ_ZP(0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0)))

/* Int quant #63 */
AI_INTQ_INFO_LIST_OBJ_DECLARE(gemm_6_output_array_intq, AI_STATIC_CONST,
  AI_BUFFER_META_FLAG_SCALE_FLOAT|AI_BUFFER_META_FLAG_ZEROPOINT_S8, 1,
  AI_PACK_INTQ_INFO(
    AI_PACK_INTQ_SCALE(0.000285901507595554f),
    AI_PACK_INTQ_ZP(1)))

/* Int quant #64 */
AI_INTQ_INFO_LIST_OBJ_DECLARE(gemm_6_weights_array_intq, AI_STATIC_CONST,
  AI_BUFFER_META_FLAG_SCALE_FLOAT|AI_BUFFER_META_FLAG_ZEROPOINT_S8, 64,
  AI_PACK_INTQ_INFO(
    AI_PACK_INTQ_SCALE(0.0009286795393563807f, 0.0006666794652119279f, 0.0009421563008800149f, 0.0007966558332554996f, 0.0006364224827848375f, 0.000743175798561424f, 0.0007026171660982072f, 0.0009165972005575895f, 0.0008607955533079803f, 0.0008385137771256268f, 0.0008355069439858198f, 0.0006866913754492998f, 0.0007057940820232034f, 0.000988138373941183f, 0.0007817784207873046f, 0.0007400531903840601f, 0.0007556994096376002f, 0.0007363930926658213f, 0.0007266151369549334f, 0.0008992368821054697f, 0.0008704930078238249f, 0.0007013767608441412f, 0.0008483148994855583f, 0.001006722915917635f, 0.0006535917636938393f, 0.0008865981362760067f, 0.0007916360045783222f, 0.0009738781373016536f, 0.0006249607540667057f, 0.000690557062625885f, 0.0008018517401069403f, 0.0007638665847480297f, 0.0007617109222337604f, 0.0006866592448204756f, 0.0010614198399707675f, 0.0008723709033802152f, 0.0008234421256929636f, 0.0007914581219665706f, 0.0009097295114770532f, 0.0006145762163214386f, 0.0009199365158565342f, 0.0007528422866016626f, 0.00065832823747769f, 0.0009363931603729725f, 0.0009214520687237382f, 0.0006912875105626881f, 0.0009132662089541554f, 0.0009155793813988566f, 0.0006769833853468299f, 0.0007566924905404449f, 0.0006415157695300877f, 0.0008378910133615136f, 0.0008410769514739513f, 0.0009777480736374855f, 0.0008654574630782008f, 0.0008067170856520534f, 0.0007370341336354613f, 0.0009842460276558995f, 0.0006465493352152407f, 0.000879345228895545f, 0.000767766498029232f, 0.0007944956887513399f, 0.000640169542748481f, 0.000843001645989716f),
    AI_PACK_INTQ_ZP(0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0)))

/* Int quant #65 */
AI_INTQ_INFO_LIST_OBJ_DECLARE(gemm_73_0_0_transpose_75_conversion_output_array_intq, AI_STATIC_CONST,
  AI_BUFFER_META_FLAG_SCALE_FLOAT|AI_BUFFER_META_FLAG_ZEROPOINT_S8, 1,
  AI_PACK_INTQ_INFO(
    AI_PACK_INTQ_SCALE(0.007227601949125528f),
    AI_PACK_INTQ_ZP(-5)))

/* Int quant #66 */
AI_INTQ_INFO_LIST_OBJ_DECLARE(gemm_73_bias_array_intq, AI_STATIC_CONST,
  AI_BUFFER_META_FLAG_SCALE_FLOAT|AI_BUFFER_META_FLAG_ZEROPOINT_S8, 1,
  AI_PACK_INTQ_INFO(
    AI_PACK_INTQ_SCALE(0.007227601949125528f),
    AI_PACK_INTQ_ZP(-5)))

/* Int quant #67 */
AI_INTQ_INFO_LIST_OBJ_DECLARE(gemm_77_output_array_intq, AI_STATIC_CONST,
  AI_BUFFER_META_FLAG_SCALE_FLOAT|AI_BUFFER_META_FLAG_ZEROPOINT_S8, 1,
  AI_PACK_INTQ_INFO(
    AI_PACK_INTQ_SCALE(0.02476748637855053f),
    AI_PACK_INTQ_ZP(-8)))

/* Int quant #68 */
AI_INTQ_INFO_LIST_OBJ_DECLARE(gemm_77_weights_array_intq, AI_STATIC_CONST,
  AI_BUFFER_META_FLAG_SCALE_FLOAT|AI_BUFFER_META_FLAG_ZEROPOINT_S8, 32,
  AI_PACK_INTQ_INFO(
    AI_PACK_INTQ_SCALE(0.002251282101497054f, 0.0018953192047774792f, 0.001842618454247713f, 0.0018761487444862723f, 0.002025810768827796f, 0.0018708924762904644f, 0.0018740678206086159f, 0.0018291048472747207f, 0.0016973339952528477f, 0.0019489225232973695f, 0.002033571247011423f, 0.0017681419849395752f, 0.0018413261277601123f, 0.0019180435920134187f, 0.001834744936786592f, 0.0019436535658314824f, 0.001806997461244464f, 0.002053286414593458f, 0.0020136141683906317f, 0.0017329620895907283f, 0.0018808728782460093f, 0.001957317115738988f, 0.0017579817213118076f, 0.0018308267462998629f, 0.001901316805742681f, 0.002158592687919736f, 0.0018795757787302136f, 0.0019238474778831005f, 0.0017953385831788182f, 0.0019100024364888668f, 0.0020194780081510544f, 0.0017804211238399148f),
    AI_PACK_INTQ_ZP(0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0)))

/* Int quant #69 */
AI_INTQ_INFO_LIST_OBJ_DECLARE(gemm_92_output_array_intq, AI_STATIC_CONST,
  AI_BUFFER_META_FLAG_SCALE_FLOAT|AI_BUFFER_META_FLAG_ZEROPOINT_S8, 1,
  AI_PACK_INTQ_INFO(
    AI_PACK_INTQ_SCALE(0.011949541978538036f),
    AI_PACK_INTQ_ZP(-128)))

/* Int quant #70 */
AI_INTQ_INFO_LIST_OBJ_DECLARE(gemm_92_weights_array_intq, AI_STATIC_CONST,
  AI_BUFFER_META_FLAG_SCALE_FLOAT|AI_BUFFER_META_FLAG_ZEROPOINT_S8, 64,
  AI_PACK_INTQ_INFO(
    AI_PACK_INTQ_SCALE(0.0019481121562421322f, 0.0021543349139392376f, 0.0017229965887963772f, 0.0019927453249692917f, 0.0017756595043465495f, 0.0020318881142884493f, 0.0018552163382992148f, 0.002041802043095231f, 0.0018917379202321172f, 0.002104113344103098f, 0.00219667493365705f, 0.002069448819383979f, 0.0017742206109687686f, 0.0019494337029755116f, 0.0017393436282873154f, 0.002056627068668604f, 0.002026511821895838f, 0.002217950066551566f, 0.0019098299089819193f, 0.002123566810041666f, 0.0020342201460152864f, 0.0019511578138917685f, 0.002012162236496806f, 0.0018648783443495631f, 0.0017503559356555343f, 0.0020650355145335197f, 0.002057750476524234f, 0.002023298293352127f, 0.0020151427015662193f, 0.0019095281604677439f, 0.0018886167090386152f, 0.0020602038130164146f, 0.002222116570919752f, 0.00206494121812284f, 0.0021302690729498863f, 0.0019487394019961357f, 0.0019506405806168914f, 0.002079353667795658f, 0.0021054293029010296f, 0.0019602254033088684f, 0.0021537779830396175f, 0.0021325184497982264f, 0.0022008458618074656f, 0.0021522105671465397f, 0.0019926889799535275f, 0.0020513536874204874f, 0.001737068174406886f, 0.002029427094385028f, 0.0022149947471916676f, 0.0020185564644634724f, 0.002109560649842024f, 0.001915351371280849f, 0.002062041312456131f, 0.0020020988304167986f, 0.002239032182842493f, 0.002371877431869507f, 0.001915094442665577f, 0.0021401129197329283f, 0.0020161960273981094f, 0.002085993532091379f, 0.0022227270528674126f, 0.002051483141258359f, 0.001952475868165493f, 0.001920109149068594f),
    AI_PACK_INTQ_ZP(0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0)))

/* Int quant #71 */
AI_INTQ_INFO_LIST_OBJ_DECLARE(gemm_93_output_array_intq, AI_STATIC_CONST,
  AI_BUFFER_META_FLAG_SCALE_FLOAT|AI_BUFFER_META_FLAG_ZEROPOINT_S8, 1,
  AI_PACK_INTQ_INFO(
    AI_PACK_INTQ_SCALE(0.02447556145489216f),
    AI_PACK_INTQ_ZP(-9)))

/* Int quant #72 */
AI_INTQ_INFO_LIST_OBJ_DECLARE(gemm_93_weights_array_intq, AI_STATIC_CONST,
  AI_BUFFER_META_FLAG_SCALE_FLOAT|AI_BUFFER_META_FLAG_ZEROPOINT_S8, 32,
  AI_PACK_INTQ_INFO(
    AI_PACK_INTQ_SCALE(0.0021185914520174265f, 0.002153897425159812f, 0.0020263311453163624f, 0.0023050534073263407f, 0.002051682909950614f, 0.0021710353903472424f, 0.0021941051818430424f, 0.0018336790380999446f, 0.002202961128205061f, 0.0021858327090740204f, 0.001936448155902326f, 0.0020682653412222862f, 0.0019951877184212208f, 0.0019575839396566153f, 0.002148614963516593f, 0.002229553647339344f, 0.0022298020776361227f, 0.002054093638435006f, 0.0021098798606544733f, 0.002141685923561454f, 0.002015919191762805f, 0.0018940024310722947f, 0.0019902947824448347f, 0.001957816071808338f, 0.002256784588098526f, 0.0022636372596025467f, 0.0023562838323414326f, 0.0022446541115641594f, 0.0020749950781464577f, 0.002035676734521985f, 0.002144973026588559f, 0.0022650316823273897f),
    AI_PACK_INTQ_ZP(0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0)))

/* Int quant #73 */
AI_INTQ_INFO_LIST_OBJ_DECLARE(gemm_9_output_array_intq, AI_STATIC_CONST,
  AI_BUFFER_META_FLAG_SCALE_FLOAT|AI_BUFFER_META_FLAG_ZEROPOINT_S8, 1,
  AI_PACK_INTQ_INFO(
    AI_PACK_INTQ_SCALE(0.00030367608997039497f),
    AI_PACK_INTQ_ZP(-1)))

/* Int quant #74 */
AI_INTQ_INFO_LIST_OBJ_DECLARE(gemm_9_weights_array_intq, AI_STATIC_CONST,
  AI_BUFFER_META_FLAG_SCALE_FLOAT|AI_BUFFER_META_FLAG_ZEROPOINT_S8, 64,
  AI_PACK_INTQ_INFO(
    AI_PACK_INTQ_SCALE(0.000901837251149118f, 0.0006464789621531963f, 0.0007697942201048136f, 0.00065962178632617f, 0.000541777175385505f, 0.0006701222155243158f, 0.0007123217801563442f, 0.0008462826372124255f, 0.0008277518209069967f, 0.0007371652754954994f, 0.0008565710741095245f, 0.0006214551976881921f, 0.0006981460610404611f, 0.0008686261717230082f, 0.0008514034561812878f, 0.000715776055585593f, 0.0008640310261398554f, 0.0007640082621946931f, 0.0006446600309573114f, 0.0008081985870376229f, 0.0008431830210611224f, 0.000595640332903713f, 0.0006522765033878386f, 0.0007870664703659713f, 0.0007535049226135015f, 0.0008791159489192069f, 0.0006568612880073488f, 0.0007829841342754662f, 0.000692236702889204f, 0.0005729976110160351f, 0.0006045483169145882f, 0.0006540503236465156f, 0.0006937491125427186f, 0.000655582407489419f, 0.0009293508483096957f, 0.0007403917261399329f, 0.000656745454762131f, 0.0007327865459956229f, 0.0007654184591956437f, 0.0006566434749402106f, 0.0009649728308431804f, 0.0007141326786950231f, 0.0006014712271280587f, 0.0006674847682006657f, 0.0008255998254753649f, 0.0005896118236705661f, 0.0009384302538819611f, 0.0007986289565451443f, 0.0006516217836178839f, 0.0005820869118906558f, 0.0005433934275060892f, 0.0007554595940746367f, 0.000760505034122616f, 0.0009674990433268249f, 0.0007599345408380032f, 0.0008052297635003924f, 0.0007191802724264562f, 0.0007466624374501407f, 0.0006799688562750816f, 0.0007381985196843743f, 0.0007248991751112044f, 0.0006809980841353536f, 0.000617939222138375f, 0.0006680375081487f),
    AI_PACK_INTQ_ZP(0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0)))

/* Int quant #75 */
AI_INTQ_INFO_LIST_OBJ_DECLARE(nl_102_output_array_intq, AI_STATIC_CONST,
  AI_BUFFER_META_FLAG_SCALE_FLOAT|AI_BUFFER_META_FLAG_ZEROPOINT_S8, 1,
  AI_PACK_INTQ_INFO(
    AI_PACK_INTQ_SCALE(0.007216472178697586f),
    AI_PACK_INTQ_ZP(-128)))

/* Int quant #76 */
AI_INTQ_INFO_LIST_OBJ_DECLARE(nl_110_output_array_intq, AI_STATIC_CONST,
  AI_BUFFER_META_FLAG_SCALE_FLOAT|AI_BUFFER_META_FLAG_ZEROPOINT_S8, 1,
  AI_PACK_INTQ_INFO(
    AI_PACK_INTQ_SCALE(0.00390625f),
    AI_PACK_INTQ_ZP(-128)))

/* Int quant #77 */
AI_INTQ_INFO_LIST_OBJ_DECLARE(nl_17_output_array_intq, AI_STATIC_CONST,
  AI_BUFFER_META_FLAG_SCALE_FLOAT|AI_BUFFER_META_FLAG_ZEROPOINT_S8, 1,
  AI_PACK_INTQ_INFO(
    AI_PACK_INTQ_SCALE(0.00390625f),
    AI_PACK_INTQ_ZP(-128)))

/* Int quant #78 */
AI_INTQ_INFO_LIST_OBJ_DECLARE(nl_35_output_array_intq, AI_STATIC_CONST,
  AI_BUFFER_META_FLAG_SCALE_FLOAT|AI_BUFFER_META_FLAG_ZEROPOINT_S8, 1,
  AI_PACK_INTQ_INFO(
    AI_PACK_INTQ_SCALE(0.14610499143600464f),
    AI_PACK_INTQ_ZP(-128)))

/* Int quant #79 */
AI_INTQ_INFO_LIST_OBJ_DECLARE(nl_51_output_array_intq, AI_STATIC_CONST,
  AI_BUFFER_META_FLAG_SCALE_FLOAT|AI_BUFFER_META_FLAG_ZEROPOINT_S8, 1,
  AI_PACK_INTQ_INFO(
    AI_PACK_INTQ_SCALE(0.003924211021512747f),
    AI_PACK_INTQ_ZP(-128)))

/* Int quant #80 */
AI_INTQ_INFO_LIST_OBJ_DECLARE(nl_68_output_array_intq, AI_STATIC_CONST,
  AI_BUFFER_META_FLAG_SCALE_FLOAT|AI_BUFFER_META_FLAG_ZEROPOINT_S8, 1,
  AI_PACK_INTQ_INFO(
    AI_PACK_INTQ_SCALE(0.00390625f),
    AI_PACK_INTQ_ZP(-128)))

/* Int quant #81 */
AI_INTQ_INFO_LIST_OBJ_DECLARE(nl_86_output_array_intq, AI_STATIC_CONST,
  AI_BUFFER_META_FLAG_SCALE_FLOAT|AI_BUFFER_META_FLAG_ZEROPOINT_S8, 1,
  AI_PACK_INTQ_INFO(
    AI_PACK_INTQ_SCALE(0.004171960521489382f),
    AI_PACK_INTQ_ZP(-128)))

/* Int quant #82 */
AI_INTQ_INFO_LIST_OBJ_DECLARE(reduce_100_Mul_0_0_eltwise_101_conversion_output_array_intq, AI_STATIC_CONST,
  AI_BUFFER_META_FLAG_SCALE_FLOAT|AI_BUFFER_META_FLAG_ZEROPOINT_S8, 1,
  AI_PACK_INTQ_INFO(
    AI_PACK_INTQ_SCALE(0.006051000207662582f),
    AI_PACK_INTQ_ZP(-128)))

/* Int quant #83 */
AI_INTQ_INFO_LIST_OBJ_DECLARE(reduce_28_Mul_0_0_conversion_29_conversion_output_array_intq, AI_STATIC_CONST,
  AI_BUFFER_META_FLAG_SCALE_FLOAT|AI_BUFFER_META_FLAG_ZEROPOINT_S8, 1,
  AI_PACK_INTQ_INFO(
    AI_PACK_INTQ_SCALE(9.43734630709514e-05f),
    AI_PACK_INTQ_ZP(-4)))

/* Int quant #84 */
AI_INTQ_INFO_LIST_OBJ_DECLARE(reduce_33_Mul_0_0_eltwise_34_conversion_output_array_intq, AI_STATIC_CONST,
  AI_BUFFER_META_FLAG_SCALE_FLOAT|AI_BUFFER_META_FLAG_ZEROPOINT_S8, 1,
  AI_PACK_INTQ_INFO(
    AI_PACK_INTQ_SCALE(7.625754278706154e-06f),
    AI_PACK_INTQ_ZP(-128)))

/* Int quant #85 */
AI_INTQ_INFO_LIST_OBJ_DECLARE(reduce_44_Mul_0_0_conversion_45_conversion_output_array_intq, AI_STATIC_CONST,
  AI_BUFFER_META_FLAG_SCALE_FLOAT|AI_BUFFER_META_FLAG_ZEROPOINT_S8, 1,
  AI_PACK_INTQ_INFO(
    AI_PACK_INTQ_SCALE(0.0017724083736538887f),
    AI_PACK_INTQ_ZP(-33)))

/* Int quant #86 */
AI_INTQ_INFO_LIST_OBJ_DECLARE(reduce_49_Mul_0_0_eltwise_50_conversion_output_array_intq, AI_STATIC_CONST,
  AI_BUFFER_META_FLAG_SCALE_FLOAT|AI_BUFFER_META_FLAG_ZEROPOINT_S8, 1,
  AI_PACK_INTQ_INFO(
    AI_PACK_INTQ_SCALE(0.007801087573170662f),
    AI_PACK_INTQ_ZP(-128)))

/* Int quant #87 */
AI_INTQ_INFO_LIST_OBJ_DECLARE(reduce_79_Mul_0_0_conversion_80_conversion_output_array_intq, AI_STATIC_CONST,
  AI_BUFFER_META_FLAG_SCALE_FLOAT|AI_BUFFER_META_FLAG_ZEROPOINT_S8, 1,
  AI_PACK_INTQ_INFO(
    AI_PACK_INTQ_SCALE(0.00048494519433006644f),
    AI_PACK_INTQ_ZP(-92)))

/* Int quant #88 */
AI_INTQ_INFO_LIST_OBJ_DECLARE(reduce_84_Mul_0_0_eltwise_85_conversion_output_array_intq, AI_STATIC_CONST,
  AI_BUFFER_META_FLAG_SCALE_FLOAT|AI_BUFFER_META_FLAG_ZEROPOINT_S8, 1,
  AI_PACK_INTQ_INFO(
    AI_PACK_INTQ_SCALE(0.0057745156809687614f),
    AI_PACK_INTQ_ZP(-128)))

/* Int quant #89 */
AI_INTQ_INFO_LIST_OBJ_DECLARE(reduce_95_Mul_0_0_conversion_96_conversion_output_array_intq, AI_STATIC_CONST,
  AI_BUFFER_META_FLAG_SCALE_FLOAT|AI_BUFFER_META_FLAG_ZEROPOINT_S8, 1,
  AI_PACK_INTQ_INFO(
    AI_PACK_INTQ_SCALE(0.002292204648256302f),
    AI_PACK_INTQ_ZP(-22)))

/* Int quant #90 */
AI_INTQ_INFO_LIST_OBJ_DECLARE(serving_default_keras_tensor_760_output_array_intq, AI_STATIC_CONST,
  AI_BUFFER_META_FLAG_SCALE_FLOAT|AI_BUFFER_META_FLAG_ZEROPOINT_S8, 1,
  AI_PACK_INTQ_INFO(
    AI_PACK_INTQ_SCALE(0.1411764770746231f),
    AI_PACK_INTQ_ZP(-128)))

/* Int quant #91 */
AI_INTQ_INFO_LIST_OBJ_DECLARE(slice_108_gather_0_output_array_intq, AI_STATIC_CONST,
  AI_BUFFER_META_FLAG_SCALE_FLOAT|AI_BUFFER_META_FLAG_ZEROPOINT_S8, 1,
  AI_PACK_INTQ_INFO(
    AI_PACK_INTQ_SCALE(0.02363693341612816f),
    AI_PACK_INTQ_ZP(0)))

/* Int quant #92 */
AI_INTQ_INFO_LIST_OBJ_DECLARE(tfl_pseudo_qconst12_array_intq, AI_STATIC_CONST,
  AI_BUFFER_META_FLAG_SCALE_FLOAT|AI_BUFFER_META_FLAG_ZEROPOINT_S8, 1,
  AI_PACK_INTQ_INFO(
    AI_PACK_INTQ_SCALE(0.00015874404925853014f),
    AI_PACK_INTQ_ZP(-10)))

/* Int quant #93 */
AI_INTQ_INFO_LIST_OBJ_DECLARE(tfl_pseudo_qconst14_array_intq, AI_STATIC_CONST,
  AI_BUFFER_META_FLAG_SCALE_FLOAT|AI_BUFFER_META_FLAG_ZEROPOINT_S8, 1,
  AI_PACK_INTQ_INFO(
    AI_PACK_INTQ_SCALE(0.000594705285038799f),
    AI_PACK_INTQ_ZP(6)))

/* Int quant #94 */
AI_INTQ_INFO_LIST_OBJ_DECLARE(tfl_pseudo_qconst16_array_intq, AI_STATIC_CONST,
  AI_BUFFER_META_FLAG_SCALE_FLOAT|AI_BUFFER_META_FLAG_ZEROPOINT_S8, 1,
  AI_PACK_INTQ_INFO(
    AI_PACK_INTQ_SCALE(8.457988087684498e-08f),
    AI_PACK_INTQ_ZP(-14)))

/* Int quant #95 */
AI_INTQ_INFO_LIST_OBJ_DECLARE(tfl_pseudo_qconst18_array_intq, AI_STATIC_CONST,
  AI_BUFFER_META_FLAG_SCALE_FLOAT|AI_BUFFER_META_FLAG_ZEROPOINT_S8, 1,
  AI_PACK_INTQ_INFO(
    AI_PACK_INTQ_SCALE(0.00013231094635557383f),
    AI_PACK_INTQ_ZP(-11)))

/* Int quant #96 */
AI_INTQ_INFO_LIST_OBJ_DECLARE(tfl_pseudo_qconst19_array_intq, AI_STATIC_CONST,
  AI_BUFFER_META_FLAG_SCALE_FLOAT|AI_BUFFER_META_FLAG_ZEROPOINT_S8, 1,
  AI_PACK_INTQ_INFO(
    AI_PACK_INTQ_SCALE(0.004088526591658592f),
    AI_PACK_INTQ_ZP(-128)))

/* Int quant #97 */
AI_INTQ_INFO_LIST_OBJ_DECLARE(tfl_pseudo_qconst2_array_intq, AI_STATIC_CONST,
  AI_BUFFER_META_FLAG_SCALE_FLOAT|AI_BUFFER_META_FLAG_ZEROPOINT_S8, 1,
  AI_PACK_INTQ_INFO(
    AI_PACK_INTQ_SCALE(0.0005759353516623378f),
    AI_PACK_INTQ_ZP(3)))

/* Int quant #98 */
AI_INTQ_INFO_LIST_OBJ_DECLARE(tfl_pseudo_qconst24_array_intq, AI_STATIC_CONST,
  AI_BUFFER_META_FLAG_SCALE_FLOAT|AI_BUFFER_META_FLAG_ZEROPOINT_S8, 1,
  AI_PACK_INTQ_INFO(
    AI_PACK_INTQ_SCALE(8.692687697475776e-05f),
    AI_PACK_INTQ_ZP(27)))

/* Int quant #99 */
AI_INTQ_INFO_LIST_OBJ_DECLARE(tfl_pseudo_qconst25_array_intq, AI_STATIC_CONST,
  AI_BUFFER_META_FLAG_SCALE_FLOAT|AI_BUFFER_META_FLAG_ZEROPOINT_S8, 1,
  AI_PACK_INTQ_INFO(
    AI_PACK_INTQ_SCALE(0.004042749293148518f),
    AI_PACK_INTQ_ZP(-128)))

/* Int quant #100 */
AI_INTQ_INFO_LIST_OBJ_DECLARE(tfl_pseudo_qconst26_array_intq, AI_STATIC_CONST,
  AI_BUFFER_META_FLAG_SCALE_FLOAT|AI_BUFFER_META_FLAG_ZEROPOINT_S8, 1,
  AI_PACK_INTQ_INFO(
    AI_PACK_INTQ_SCALE(5.882353271147167e-09f),
    AI_PACK_INTQ_ZP(-43)))

/* Int quant #101 */
AI_INTQ_INFO_LIST_OBJ_DECLARE(tfl_pseudo_qconst29_array_intq, AI_STATIC_CONST,
  AI_BUFFER_META_FLAG_SCALE_FLOAT|AI_BUFFER_META_FLAG_ZEROPOINT_S8, 1,
  AI_PACK_INTQ_INFO(
    AI_PACK_INTQ_SCALE(0.0001126533024944365f),
    AI_PACK_INTQ_ZP(22)))

/* Int quant #102 */
AI_INTQ_INFO_LIST_OBJ_DECLARE(tfl_pseudo_qconst3_array_intq, AI_STATIC_CONST,
  AI_BUFFER_META_FLAG_SCALE_FLOAT|AI_BUFFER_META_FLAG_ZEROPOINT_S8, 1,
  AI_PACK_INTQ_INFO(
    AI_PACK_INTQ_SCALE(0.004315225873142481f),
    AI_PACK_INTQ_ZP(-128)))

/* Int quant #103 */
AI_INTQ_INFO_LIST_OBJ_DECLARE(tfl_pseudo_qconst31_array_intq, AI_STATIC_CONST,
  AI_BUFFER_META_FLAG_SCALE_FLOAT|AI_BUFFER_META_FLAG_ZEROPOINT_S8, 1,
  AI_PACK_INTQ_INFO(
    AI_PACK_INTQ_SCALE(0.0006932419491931796f),
    AI_PACK_INTQ_ZP(-128)))

/* Int quant #104 */
AI_INTQ_INFO_LIST_OBJ_DECLARE(tfl_pseudo_qconst32_array_intq, AI_STATIC_CONST,
  AI_BUFFER_META_FLAG_SCALE_FLOAT|AI_BUFFER_META_FLAG_ZEROPOINT_S8, 1,
  AI_PACK_INTQ_INFO(
    AI_PACK_INTQ_SCALE(0.0005862358957529068f),
    AI_PACK_INTQ_ZP(-2)))

/* Int quant #105 */
AI_INTQ_INFO_LIST_OBJ_DECLARE(tfl_pseudo_qconst34_array_intq, AI_STATIC_CONST,
  AI_BUFFER_META_FLAG_SCALE_FLOAT|AI_BUFFER_META_FLAG_ZEROPOINT_S8, 1,
  AI_PACK_INTQ_INFO(
    AI_PACK_INTQ_SCALE(5.93441473739631e-09f),
    AI_PACK_INTQ_ZP(4)))

/* Int quant #106 */
AI_INTQ_INFO_LIST_OBJ_DECLARE(tfl_pseudo_qconst36_array_intq, AI_STATIC_CONST,
  AI_BUFFER_META_FLAG_SCALE_FLOAT|AI_BUFFER_META_FLAG_ZEROPOINT_S8, 1,
  AI_PACK_INTQ_INFO(
    AI_PACK_INTQ_SCALE(0.0006975951255299151f),
    AI_PACK_INTQ_ZP(14)))

/* Int quant #107 */
AI_INTQ_INFO_LIST_OBJ_DECLARE(tfl_pseudo_qconst8_array_intq, AI_STATIC_CONST,
  AI_BUFFER_META_FLAG_SCALE_FLOAT|AI_BUFFER_META_FLAG_ZEROPOINT_S8, 1,
  AI_PACK_INTQ_INFO(
    AI_PACK_INTQ_SCALE(0.00014282217307481915f),
    AI_PACK_INTQ_ZP(-7)))

/* Int quant #108 */
AI_INTQ_INFO_LIST_OBJ_DECLARE(tfl_pseudo_qconst9_array_intq, AI_STATIC_CONST,
  AI_BUFFER_META_FLAG_SCALE_FLOAT|AI_BUFFER_META_FLAG_ZEROPOINT_S8, 1,
  AI_PACK_INTQ_INFO(
    AI_PACK_INTQ_SCALE(0.004076093900948763f),
    AI_PACK_INTQ_ZP(-128)))

/* Int quant #109 */
AI_INTQ_INFO_LIST_OBJ_DECLARE(transpose_12_output_array_intq, AI_STATIC_CONST,
  AI_BUFFER_META_FLAG_SCALE_FLOAT|AI_BUFFER_META_FLAG_ZEROPOINT_S8, 1,
  AI_PACK_INTQ_INFO(
    AI_PACK_INTQ_SCALE(0.0008392884046770632f),
    AI_PACK_INTQ_ZP(-3)))

/* Int quant #110 */
AI_INTQ_INFO_LIST_OBJ_DECLARE(transpose_13_output_array_intq, AI_STATIC_CONST,
  AI_BUFFER_META_FLAG_SCALE_FLOAT|AI_BUFFER_META_FLAG_ZEROPOINT_S8, 1,
  AI_PACK_INTQ_INFO(
    AI_PACK_INTQ_SCALE(0.0002859008382074535f),
    AI_PACK_INTQ_ZP(1)))

/* Int quant #111 */
AI_INTQ_INFO_LIST_OBJ_DECLARE(transpose_21_output_array_intq, AI_STATIC_CONST,
  AI_BUFFER_META_FLAG_SCALE_FLOAT|AI_BUFFER_META_FLAG_ZEROPOINT_S8, 1,
  AI_PACK_INTQ_INFO(
    AI_PACK_INTQ_SCALE(0.00032458879286423326f),
    AI_PACK_INTQ_ZP(2)))

/* Int quant #112 */
AI_INTQ_INFO_LIST_OBJ_DECLARE(transpose_24_output_array_intq, AI_STATIC_CONST,
  AI_BUFFER_META_FLAG_SCALE_FLOAT|AI_BUFFER_META_FLAG_ZEROPOINT_S8, 1,
  AI_PACK_INTQ_INFO(
    AI_PACK_INTQ_SCALE(0.0002066252927761525f),
    AI_PACK_INTQ_ZP(19)))

/* Int quant #113 */
AI_INTQ_INFO_LIST_OBJ_DECLARE(transpose_63_output_array_intq, AI_STATIC_CONST,
  AI_BUFFER_META_FLAG_SCALE_FLOAT|AI_BUFFER_META_FLAG_ZEROPOINT_S8, 1,
  AI_PACK_INTQ_INFO(
    AI_PACK_INTQ_SCALE(0.0158762875944376f),
    AI_PACK_INTQ_ZP(1)))

/* Int quant #114 */
AI_INTQ_INFO_LIST_OBJ_DECLARE(transpose_64_output_array_intq, AI_STATIC_CONST,
  AI_BUFFER_META_FLAG_SCALE_FLOAT|AI_BUFFER_META_FLAG_ZEROPOINT_S8, 1,
  AI_PACK_INTQ_INFO(
    AI_PACK_INTQ_SCALE(0.012072890065610409f),
    AI_PACK_INTQ_ZP(-17)))

/* Int quant #115 */
AI_INTQ_INFO_LIST_OBJ_DECLARE(transpose_72_output_array_intq, AI_STATIC_CONST,
  AI_BUFFER_META_FLAG_SCALE_FLOAT|AI_BUFFER_META_FLAG_ZEROPOINT_S8, 1,
  AI_PACK_INTQ_INFO(
    AI_PACK_INTQ_SCALE(0.00822153128683567f),
    AI_PACK_INTQ_ZP(10)))

/* Int quant #116 */
AI_INTQ_INFO_LIST_OBJ_DECLARE(transpose_75_output_array_intq, AI_STATIC_CONST,
  AI_BUFFER_META_FLAG_SCALE_FLOAT|AI_BUFFER_META_FLAG_ZEROPOINT_S8, 1,
  AI_PACK_INTQ_INFO(
    AI_PACK_INTQ_SCALE(0.007227601949125528f),
    AI_PACK_INTQ_ZP(-5)))

/**  Tensor declarations section  *********************************************/
/* Tensor #0 */
AI_TENSOR_OBJ_DECLARE(
  arith_constant, AI_STATIC,
  0, 0x0,
  AI_SHAPE_INIT(4, 1, 1, 1, 1), AI_STRIDE_INIT(4, 4, 4, 4, 4),
  1, &arith_constant_array, NULL)

/* Tensor #1 */
AI_TENSOR_OBJ_DECLARE(
  arith_constant1, AI_STATIC,
  1, 0x0,
  AI_SHAPE_INIT(4, 1, 1, 1, 1), AI_STRIDE_INIT(4, 4, 4, 4, 4),
  1, &arith_constant1_array, NULL)

/* Tensor #2 */
AI_TENSOR_OBJ_DECLARE(
  cast_1_output, AI_STATIC,
  2, 0x0,
  AI_SHAPE_INIT(4, 1, 5, 1, 1), AI_STRIDE_INIT(4, 4, 4, 20, 20),
  1, &cast_1_output_array, NULL)

/* Tensor #3 */
AI_TENSOR_OBJ_DECLARE(
  conversion_0_output, AI_STATIC,
  3, 0x0,
  AI_SHAPE_INIT(4, 1, 5, 1, 1), AI_STRIDE_INIT(4, 4, 4, 20, 20),
  1, &conversion_0_output_array, NULL)

/* Tensor #4 */
AI_TENSOR_OBJ_DECLARE(
  conversion_29_output, AI_STATIC,
  4, 0x0,
  AI_SHAPE_INIT(4, 1, 1, 1, 5), AI_STRIDE_INIT(4, 4, 4, 4, 4),
  1, &conversion_29_output_array, NULL)

/* Tensor #5 */
AI_TENSOR_OBJ_DECLARE(
  conversion_31_output, AI_STATIC,
  5, 0x1,
  AI_SHAPE_INIT(4, 1, 1, 1, 5), AI_STRIDE_INIT(4, 1, 1, 1, 1),
  1, &conversion_31_output_array, &conversion_31_output_array_intq)

/* Tensor #6 */
AI_TENSOR_OBJ_DECLARE(
  conversion_45_output, AI_STATIC,
  6, 0x0,
  AI_SHAPE_INIT(4, 1, 1, 1, 5), AI_STRIDE_INIT(4, 4, 4, 4, 4),
  1, &conversion_45_output_array, NULL)

/* Tensor #7 */
AI_TENSOR_OBJ_DECLARE(
  conversion_47_output, AI_STATIC,
  7, 0x1,
  AI_SHAPE_INIT(4, 1, 1, 1, 5), AI_STRIDE_INIT(4, 1, 1, 1, 1),
  1, &conversion_47_output_array, &conversion_47_output_array_intq)

/* Tensor #8 */
AI_TENSOR_OBJ_DECLARE(
  conversion_80_output, AI_STATIC,
  8, 0x0,
  AI_SHAPE_INIT(4, 1, 1, 1, 5), AI_STRIDE_INIT(4, 4, 4, 4, 4),
  1, &conversion_80_output_array, NULL)

/* Tensor #9 */
AI_TENSOR_OBJ_DECLARE(
  conversion_82_output, AI_STATIC,
  9, 0x1,
  AI_SHAPE_INIT(4, 1, 1, 1, 5), AI_STRIDE_INIT(4, 1, 1, 1, 1),
  1, &conversion_82_output_array, &conversion_82_output_array_intq)

/* Tensor #10 */
AI_TENSOR_OBJ_DECLARE(
  conversion_96_output, AI_STATIC,
  10, 0x0,
  AI_SHAPE_INIT(4, 1, 1, 1, 5), AI_STRIDE_INIT(4, 4, 4, 4, 4),
  1, &conversion_96_output_array, NULL)

/* Tensor #11 */
AI_TENSOR_OBJ_DECLARE(
  conversion_98_output, AI_STATIC,
  11, 0x1,
  AI_SHAPE_INIT(4, 1, 1, 1, 5), AI_STRIDE_INIT(4, 1, 1, 1, 1),
  1, &conversion_98_output_array, &conversion_98_output_array_intq)

/* Tensor #12 */
AI_TENSOR_OBJ_DECLARE(
  eltwise_101_output, AI_STATIC,
  12, 0x1,
  AI_SHAPE_INIT(4, 1, 1, 1, 5), AI_STRIDE_INIT(4, 1, 1, 1, 1),
  1, &eltwise_101_output_array, &eltwise_101_output_array_intq)

/* Tensor #13 */
AI_TENSOR_OBJ_DECLARE(
  eltwise_103_output, AI_STATIC,
  13, 0x1,
  AI_SHAPE_INIT(4, 1, 32, 1, 5), AI_STRIDE_INIT(4, 1, 1, 32, 32),
  1, &eltwise_103_output_array, &eltwise_103_output_array_intq)

/* Tensor #14 */
AI_TENSOR_OBJ_DECLARE(
  eltwise_104_output, AI_STATIC,
  14, 0x1,
  AI_SHAPE_INIT(4, 1, 32, 1, 5), AI_STRIDE_INIT(4, 1, 1, 32, 32),
  1, &eltwise_104_output_array, &eltwise_104_output_array_intq)

/* Tensor #15 */
AI_TENSOR_OBJ_DECLARE(
  eltwise_105_output, AI_STATIC,
  15, 0x1,
  AI_SHAPE_INIT(4, 1, 32, 1, 5), AI_STRIDE_INIT(4, 1, 1, 32, 32),
  1, &eltwise_105_output_array, &eltwise_105_output_array_intq)

/* Tensor #16 */
AI_TENSOR_OBJ_DECLARE(
  eltwise_106_output, AI_STATIC,
  16, 0x1,
  AI_SHAPE_INIT(4, 1, 32, 1, 5), AI_STRIDE_INIT(4, 1, 1, 32, 32),
  1, &eltwise_106_output_array, &eltwise_106_output_array_intq)

/* Tensor #17 */
AI_TENSOR_OBJ_DECLARE(
  eltwise_107_output, AI_STATIC,
  17, 0x1,
  AI_SHAPE_INIT(4, 1, 32, 1, 5), AI_STRIDE_INIT(4, 1, 1, 32, 32),
  1, &eltwise_107_output_array, &eltwise_107_output_array_intq)

/* Tensor #18 */
AI_TENSOR_OBJ_DECLARE(
  eltwise_11_output, AI_STATIC,
  18, 0x1,
  AI_SHAPE_INIT(4, 1, 32, 2, 5), AI_STRIDE_INIT(4, 1, 1, 32, 64),
  1, &eltwise_11_output_array, &eltwise_11_output_array_intq)

/* Tensor #19 */
AI_TENSOR_OBJ_DECLARE(
  eltwise_15_output, AI_STATIC,
  19, 0x1,
  AI_SHAPE_INIT(4, 1, 5, 5, 2), AI_STRIDE_INIT(4, 1, 1, 5, 25),
  1, &eltwise_15_output_array, &eltwise_15_output_array_intq)

/* Tensor #20 */
AI_TENSOR_OBJ_DECLARE(
  eltwise_20_output, AI_STATIC,
  20, 0x1,
  AI_SHAPE_INIT(4, 1, 32, 2, 5), AI_STRIDE_INIT(4, 1, 1, 32, 64),
  1, &eltwise_20_output_array, &eltwise_20_output_array_intq)

/* Tensor #21 */
AI_TENSOR_OBJ_DECLARE(
  eltwise_27_0_0_reduce_28_conversion_output, AI_STATIC,
  21, 0x0,
  AI_SHAPE_INIT(4, 1, 32, 1, 5), AI_STRIDE_INIT(4, 4, 4, 128, 128),
  1, &eltwise_27_0_0_reduce_28_conversion_output_array, NULL)

/* Tensor #22 */
AI_TENSOR_OBJ_DECLARE(
  eltwise_27_output, AI_STATIC,
  22, 0x1,
  AI_SHAPE_INIT(4, 1, 32, 1, 5), AI_STRIDE_INIT(4, 1, 1, 32, 32),
  1, &eltwise_27_output_array, &eltwise_27_output_array_intq)

/* Tensor #23 */
AI_TENSOR_OBJ_DECLARE(
  eltwise_2_output, AI_STATIC,
  23, 0x0,
  AI_SHAPE_INIT(4, 1, 5, 1, 1), AI_STRIDE_INIT(4, 1, 1, 5, 5),
  1, &eltwise_2_output_array, NULL)

/* Tensor #24 */
AI_TENSOR_OBJ_DECLARE(
  eltwise_32_output, AI_STATIC,
  24, 0x0,
  AI_SHAPE_INIT(4, 1, 32, 1, 5), AI_STRIDE_INIT(4, 4, 4, 128, 128),
  1, &eltwise_32_output_array, NULL)

/* Tensor #25 */
AI_TENSOR_OBJ_DECLARE(
  eltwise_34_output, AI_STATIC,
  25, 0x1,
  AI_SHAPE_INIT(4, 1, 1, 1, 5), AI_STRIDE_INIT(4, 1, 1, 1, 1),
  1, &eltwise_34_output_array, &eltwise_34_output_array_intq)

/* Tensor #26 */
AI_TENSOR_OBJ_DECLARE(
  eltwise_36_output, AI_STATIC,
  26, 0x1,
  AI_SHAPE_INIT(4, 1, 32, 1, 5), AI_STRIDE_INIT(4, 1, 1, 32, 32),
  1, &eltwise_36_output_array, &eltwise_36_output_array_intq)

/* Tensor #27 */
AI_TENSOR_OBJ_DECLARE(
  eltwise_37_output, AI_STATIC,
  27, 0x1,
  AI_SHAPE_INIT(4, 1, 32, 1, 5), AI_STRIDE_INIT(4, 1, 1, 32, 32),
  1, &eltwise_37_output_array, &eltwise_37_output_array_intq)

/* Tensor #28 */
AI_TENSOR_OBJ_DECLARE(
  eltwise_38_output, AI_STATIC,
  28, 0x1,
  AI_SHAPE_INIT(4, 1, 32, 1, 5), AI_STRIDE_INIT(4, 1, 1, 32, 32),
  1, &eltwise_38_output_array, &eltwise_38_output_array_intq)

/* Tensor #29 */
AI_TENSOR_OBJ_DECLARE(
  eltwise_39_output, AI_STATIC,
  29, 0x1,
  AI_SHAPE_INIT(4, 1, 32, 1, 5), AI_STRIDE_INIT(4, 1, 1, 32, 32),
  1, &eltwise_39_output_array, &eltwise_39_output_array_intq)

/* Tensor #30 */
AI_TENSOR_OBJ_DECLARE(
  eltwise_3_output, AI_STATIC,
  30, 0x0,
  AI_SHAPE_INIT(4, 1, 5, 1, 1), AI_STRIDE_INIT(4, 4, 4, 20, 20),
  1, &eltwise_3_output_array, NULL)

/* Tensor #31 */
AI_TENSOR_OBJ_DECLARE(
  eltwise_40_output, AI_STATIC,
  31, 0x1,
  AI_SHAPE_INIT(4, 1, 32, 1, 5), AI_STRIDE_INIT(4, 1, 1, 32, 32),
  1, &eltwise_40_output_array, &eltwise_40_output_array_intq)

/* Tensor #32 */
AI_TENSOR_OBJ_DECLARE(
  eltwise_43_0_0_reduce_44_conversion_output, AI_STATIC,
  32, 0x0,
  AI_SHAPE_INIT(4, 1, 32, 1, 5), AI_STRIDE_INIT(4, 4, 4, 128, 128),
  1, &eltwise_43_0_0_reduce_44_conversion_output_array, NULL)

/* Tensor #33 */
AI_TENSOR_OBJ_DECLARE(
  eltwise_43_output, AI_STATIC,
  33, 0x1,
  AI_SHAPE_INIT(4, 1, 32, 1, 5), AI_STRIDE_INIT(4, 1, 1, 32, 32),
  1, &eltwise_43_output_array, &eltwise_43_output_array_intq)

/* Tensor #34 */
AI_TENSOR_OBJ_DECLARE(
  eltwise_48_output, AI_STATIC,
  34, 0x0,
  AI_SHAPE_INIT(4, 1, 32, 1, 5), AI_STRIDE_INIT(4, 4, 4, 128, 128),
  1, &eltwise_48_output_array, NULL)

/* Tensor #35 */
AI_TENSOR_OBJ_DECLARE(
  eltwise_50_output, AI_STATIC,
  35, 0x1,
  AI_SHAPE_INIT(4, 1, 1, 1, 5), AI_STRIDE_INIT(4, 1, 1, 1, 1),
  1, &eltwise_50_output_array, &eltwise_50_output_array_intq)

/* Tensor #36 */
AI_TENSOR_OBJ_DECLARE(
  eltwise_52_output, AI_STATIC,
  36, 0x1,
  AI_SHAPE_INIT(4, 1, 32, 1, 5), AI_STRIDE_INIT(4, 1, 1, 32, 32),
  1, &eltwise_52_output_array, &eltwise_52_output_array_intq)

/* Tensor #37 */
AI_TENSOR_OBJ_DECLARE(
  eltwise_53_output, AI_STATIC,
  37, 0x1,
  AI_SHAPE_INIT(4, 1, 32, 1, 5), AI_STRIDE_INIT(4, 1, 1, 32, 32),
  1, &eltwise_53_output_array, &eltwise_53_output_array_intq)

/* Tensor #38 */
AI_TENSOR_OBJ_DECLARE(
  eltwise_54_output, AI_STATIC,
  38, 0x1,
  AI_SHAPE_INIT(4, 1, 32, 1, 5), AI_STRIDE_INIT(4, 1, 1, 32, 32),
  1, &eltwise_54_output_array, &eltwise_54_output_array_intq)

/* Tensor #39 */
AI_TENSOR_OBJ_DECLARE(
  eltwise_55_output, AI_STATIC,
  39, 0x1,
  AI_SHAPE_INIT(4, 1, 32, 1, 5), AI_STRIDE_INIT(4, 1, 1, 32, 32),
  1, &eltwise_55_output_array, &eltwise_55_output_array_intq)

/* Tensor #40 */
AI_TENSOR_OBJ_DECLARE(
  eltwise_56_output, AI_STATIC,
  40, 0x1,
  AI_SHAPE_INIT(4, 1, 32, 1, 5), AI_STRIDE_INIT(4, 1, 1, 32, 32),
  1, &eltwise_56_output_array, &eltwise_56_output_array_intq)

/* Tensor #41 */
AI_TENSOR_OBJ_DECLARE(
  eltwise_59_output, AI_STATIC,
  41, 0x1,
  AI_SHAPE_INIT(4, 1, 32, 2, 5), AI_STRIDE_INIT(4, 1, 1, 32, 64),
  1, &eltwise_59_output_array, &eltwise_59_output_array_intq)

/* Tensor #42 */
AI_TENSOR_OBJ_DECLARE(
  eltwise_62_output, AI_STATIC,
  42, 0x1,
  AI_SHAPE_INIT(4, 1, 32, 2, 5), AI_STRIDE_INIT(4, 1, 1, 32, 64),
  1, &eltwise_62_output_array, &eltwise_62_output_array_intq)

/* Tensor #43 */
AI_TENSOR_OBJ_DECLARE(
  eltwise_66_output, AI_STATIC,
  43, 0x1,
  AI_SHAPE_INIT(4, 1, 5, 5, 2), AI_STRIDE_INIT(4, 1, 1, 5, 25),
  1, &eltwise_66_output_array, &eltwise_66_output_array_intq)

/* Tensor #44 */
AI_TENSOR_OBJ_DECLARE(
  eltwise_71_output, AI_STATIC,
  44, 0x1,
  AI_SHAPE_INIT(4, 1, 32, 2, 5), AI_STRIDE_INIT(4, 1, 1, 32, 64),
  1, &eltwise_71_output_array, &eltwise_71_output_array_intq)

/* Tensor #45 */
AI_TENSOR_OBJ_DECLARE(
  eltwise_78_0_0_reduce_79_conversion_output, AI_STATIC,
  45, 0x0,
  AI_SHAPE_INIT(4, 1, 32, 1, 5), AI_STRIDE_INIT(4, 4, 4, 128, 128),
  1, &eltwise_78_0_0_reduce_79_conversion_output_array, NULL)

/* Tensor #46 */
AI_TENSOR_OBJ_DECLARE(
  eltwise_78_output, AI_STATIC,
  46, 0x1,
  AI_SHAPE_INIT(4, 1, 32, 1, 5), AI_STRIDE_INIT(4, 1, 1, 32, 32),
  1, &eltwise_78_output_array, &eltwise_78_output_array_intq)

/* Tensor #47 */
AI_TENSOR_OBJ_DECLARE(
  eltwise_83_output, AI_STATIC,
  47, 0x0,
  AI_SHAPE_INIT(4, 1, 32, 1, 5), AI_STRIDE_INIT(4, 4, 4, 128, 128),
  1, &eltwise_83_output_array, NULL)

/* Tensor #48 */
AI_TENSOR_OBJ_DECLARE(
  eltwise_85_output, AI_STATIC,
  48, 0x1,
  AI_SHAPE_INIT(4, 1, 1, 1, 5), AI_STRIDE_INIT(4, 1, 1, 1, 1),
  1, &eltwise_85_output_array, &eltwise_85_output_array_intq)

/* Tensor #49 */
AI_TENSOR_OBJ_DECLARE(
  eltwise_87_output, AI_STATIC,
  49, 0x1,
  AI_SHAPE_INIT(4, 1, 32, 1, 5), AI_STRIDE_INIT(4, 1, 1, 32, 32),
  1, &eltwise_87_output_array, &eltwise_87_output_array_intq)

/* Tensor #50 */
AI_TENSOR_OBJ_DECLARE(
  eltwise_88_output, AI_STATIC,
  50, 0x1,
  AI_SHAPE_INIT(4, 1, 32, 1, 5), AI_STRIDE_INIT(4, 1, 1, 32, 32),
  1, &eltwise_88_output_array, &eltwise_88_output_array_intq)

/* Tensor #51 */
AI_TENSOR_OBJ_DECLARE(
  eltwise_89_output, AI_STATIC,
  51, 0x1,
  AI_SHAPE_INIT(4, 1, 32, 1, 5), AI_STRIDE_INIT(4, 1, 1, 32, 32),
  1, &eltwise_89_output_array, &eltwise_89_output_array_intq)

/* Tensor #52 */
AI_TENSOR_OBJ_DECLARE(
  eltwise_8_output, AI_STATIC,
  52, 0x1,
  AI_SHAPE_INIT(4, 1, 32, 2, 5), AI_STRIDE_INIT(4, 1, 1, 32, 64),
  1, &eltwise_8_output_array, &eltwise_8_output_array_intq)

/* Tensor #53 */
AI_TENSOR_OBJ_DECLARE(
  eltwise_90_output, AI_STATIC,
  53, 0x1,
  AI_SHAPE_INIT(4, 1, 32, 1, 5), AI_STRIDE_INIT(4, 1, 1, 32, 32),
  1, &eltwise_90_output_array, &eltwise_90_output_array_intq)

/* Tensor #54 */
AI_TENSOR_OBJ_DECLARE(
  eltwise_91_output, AI_STATIC,
  54, 0x1,
  AI_SHAPE_INIT(4, 1, 32, 1, 5), AI_STRIDE_INIT(4, 1, 1, 32, 32),
  1, &eltwise_91_output_array, &eltwise_91_output_array_intq)

/* Tensor #55 */
AI_TENSOR_OBJ_DECLARE(
  eltwise_94_0_0_reduce_95_conversion_output, AI_STATIC,
  55, 0x0,
  AI_SHAPE_INIT(4, 1, 32, 1, 5), AI_STRIDE_INIT(4, 4, 4, 128, 128),
  1, &eltwise_94_0_0_reduce_95_conversion_output_array, NULL)

/* Tensor #56 */
AI_TENSOR_OBJ_DECLARE(
  eltwise_94_output, AI_STATIC,
  56, 0x1,
  AI_SHAPE_INIT(4, 1, 32, 1, 5), AI_STRIDE_INIT(4, 1, 1, 32, 32),
  1, &eltwise_94_output_array, &eltwise_94_output_array_intq)

/* Tensor #57 */
AI_TENSOR_OBJ_DECLARE(
  eltwise_99_output, AI_STATIC,
  57, 0x0,
  AI_SHAPE_INIT(4, 1, 32, 1, 5), AI_STRIDE_INIT(4, 4, 4, 128, 128),
  1, &eltwise_99_output_array, NULL)

/* Tensor #58 */
AI_TENSOR_OBJ_DECLARE(
  gather_5_output, AI_STATIC,
  58, 0x1,
  AI_SHAPE_INIT(4, 1, 32, 1, 5), AI_STRIDE_INIT(4, 1, 1, 32, 32),
  1, &gather_5_output_array, &gather_5_output_array_intq)

/* Tensor #59 */
AI_TENSOR_OBJ_DECLARE(
  gemm_109_bias, AI_STATIC,
  59, 0x0,
  AI_SHAPE_INIT(4, 1, 100, 1, 1), AI_STRIDE_INIT(4, 4, 4, 400, 400),
  1, &gemm_109_bias_array, NULL)

/* Tensor #60 */
AI_TENSOR_OBJ_DECLARE(
  gemm_109_output, AI_STATIC,
  60, 0x1,
  AI_SHAPE_INIT(4, 1, 100, 1, 1), AI_STRIDE_INIT(4, 1, 1, 100, 100),
  1, &gemm_109_output_array, &gemm_109_output_array_intq)

/* Tensor #61 */
AI_TENSOR_OBJ_DECLARE(
  gemm_109_scratch0, AI_STATIC,
  61, 0x0,
  AI_SHAPE_INIT(4, 1, 532, 1, 1), AI_STRIDE_INIT(4, 2, 2, 1064, 1064),
  1, &gemm_109_scratch0_array, NULL)

/* Tensor #62 */
AI_TENSOR_OBJ_DECLARE(
  gemm_109_weights, AI_STATIC,
  62, 0x1,
  AI_SHAPE_INIT(4, 32, 100, 1, 1), AI_STRIDE_INIT(4, 1, 32, 3200, 3200),
  1, &gemm_109_weights_array, &gemm_109_weights_array_intq)

/* Tensor #63 */
AI_TENSOR_OBJ_DECLARE(
  gemm_14_0_0_eltwise_15_conversion_output, AI_STATIC,
  63, 0x1,
  AI_SHAPE_INIT(4, 1, 5, 5, 2), AI_STRIDE_INIT(4, 1, 1, 5, 25),
  1, &gemm_14_0_0_eltwise_15_conversion_output_array, &gemm_14_0_0_eltwise_15_conversion_output_array_intq)

/* Tensor #64 */
AI_TENSOR_OBJ_DECLARE(
  gemm_14_bias, AI_STATIC,
  64, 0x1,
  AI_SHAPE_INIT(4, 1, 1, 1, 1), AI_STRIDE_INIT(4, 1, 1, 1, 1),
  1, &gemm_14_bias_array, &gemm_14_bias_array_intq)

/* Tensor #65 */
AI_TENSOR_OBJ_DECLARE(
  gemm_14_bias_0_2_gemm_14_conversion_output, AI_STATIC,
  65, 0x0,
  AI_SHAPE_INIT(4, 1, 1, 1, 1), AI_STRIDE_INIT(4, 4, 4, 4, 4),
  1, &gemm_14_bias_0_2_gemm_14_conversion_output_array, NULL)

/* Tensor #66 */
AI_TENSOR_OBJ_DECLARE(
  gemm_14_output, AI_STATIC,
  66, 0x0,
  AI_SHAPE_INIT(4, 1, 5, 5, 2), AI_STRIDE_INIT(4, 4, 4, 20, 100),
  1, &gemm_14_output_array, NULL)

/* Tensor #67 */
AI_TENSOR_OBJ_DECLARE(
  gemm_18_output, AI_STATIC,
  67, 0x1,
  AI_SHAPE_INIT(4, 1, 64, 1, 5), AI_STRIDE_INIT(4, 1, 1, 64, 64),
  1, &gemm_18_output_array, &gemm_18_output_array_intq)

/* Tensor #68 */
AI_TENSOR_OBJ_DECLARE(
  gemm_18_output0, AI_STATIC,
  68, 0x1,
  AI_SHAPE_INIT(4, 1, 32, 2, 5), AI_STRIDE_INIT(4, 1, 1, 32, 64),
  1, &gemm_18_output_array, &gemm_18_output_array_intq)

/* Tensor #69 */
AI_TENSOR_OBJ_DECLARE(
  gemm_18_scratch0, AI_STATIC,
  69, 0x0,
  AI_SHAPE_INIT(4, 1, 768, 1, 1), AI_STRIDE_INIT(4, 1, 1, 768, 768),
  1, &gemm_18_scratch0_array, NULL)

/* Tensor #70 */
AI_TENSOR_OBJ_DECLARE(
  gemm_18_weights, AI_STATIC,
  70, 0x1,
  AI_SHAPE_INIT(4, 32, 1, 1, 64), AI_STRIDE_INIT(4, 1, 32, 2048, 2048),
  1, &gemm_18_weights_array, &gemm_18_weights_array_intq)

/* Tensor #71 */
AI_TENSOR_OBJ_DECLARE(
  gemm_22_0_0_transpose_24_conversion_output, AI_STATIC,
  71, 0x1,
  AI_SHAPE_INIT(4, 1, 32, 5, 2), AI_STRIDE_INIT(4, 1, 1, 32, 160),
  1, &gemm_22_0_0_transpose_24_conversion_output_array, &gemm_22_0_0_transpose_24_conversion_output_array_intq)

/* Tensor #72 */
AI_TENSOR_OBJ_DECLARE(
  gemm_22_bias, AI_STATIC,
  72, 0x1,
  AI_SHAPE_INIT(4, 1, 1, 1, 1), AI_STRIDE_INIT(4, 1, 1, 1, 1),
  1, &gemm_22_bias_array, &gemm_22_bias_array_intq)

/* Tensor #73 */
AI_TENSOR_OBJ_DECLARE(
  gemm_22_bias_0_2_gemm_22_conversion_output, AI_STATIC,
  73, 0x0,
  AI_SHAPE_INIT(4, 1, 1, 1, 1), AI_STRIDE_INIT(4, 4, 4, 4, 4),
  1, &gemm_22_bias_0_2_gemm_22_conversion_output_array, NULL)

/* Tensor #74 */
AI_TENSOR_OBJ_DECLARE(
  gemm_22_output, AI_STATIC,
  74, 0x0,
  AI_SHAPE_INIT(4, 1, 32, 5, 2), AI_STRIDE_INIT(4, 4, 4, 128, 640),
  1, &gemm_22_output_array, NULL)

/* Tensor #75 */
AI_TENSOR_OBJ_DECLARE(
  gemm_26_bias, AI_STATIC,
  75, 0x0,
  AI_SHAPE_INIT(4, 1, 32, 1, 1), AI_STRIDE_INIT(4, 4, 4, 128, 128),
  1, &gemm_26_bias_array, NULL)

/* Tensor #76 */
AI_TENSOR_OBJ_DECLARE(
  gemm_26_output, AI_STATIC,
  76, 0x1,
  AI_SHAPE_INIT(4, 1, 32, 1, 5), AI_STRIDE_INIT(4, 1, 1, 32, 32),
  1, &gemm_26_output_array, &gemm_26_output_array_intq)

/* Tensor #77 */
AI_TENSOR_OBJ_DECLARE(
  gemm_26_scratch0, AI_STATIC,
  77, 0x0,
  AI_SHAPE_INIT(4, 1, 576, 1, 1), AI_STRIDE_INIT(4, 1, 1, 576, 576),
  1, &gemm_26_scratch0_array, NULL)

/* Tensor #78 */
AI_TENSOR_OBJ_DECLARE(
  gemm_26_weights, AI_STATIC,
  78, 0x1,
  AI_SHAPE_INIT(4, 64, 1, 1, 32), AI_STRIDE_INIT(4, 1, 64, 2048, 2048),
  1, &gemm_26_weights_array, &gemm_26_weights_array_intq)

/* Tensor #79 */
AI_TENSOR_OBJ_DECLARE(
  gemm_41_bias, AI_STATIC,
  79, 0x0,
  AI_SHAPE_INIT(4, 1, 64, 1, 1), AI_STRIDE_INIT(4, 4, 4, 256, 256),
  1, &gemm_41_bias_array, NULL)

/* Tensor #80 */
AI_TENSOR_OBJ_DECLARE(
  gemm_41_output, AI_STATIC,
  80, 0x1,
  AI_SHAPE_INIT(4, 1, 64, 1, 5), AI_STRIDE_INIT(4, 1, 1, 64, 64),
  1, &gemm_41_output_array, &gemm_41_output_array_intq)

/* Tensor #81 */
AI_TENSOR_OBJ_DECLARE(
  gemm_41_scratch0, AI_STATIC,
  81, 0x0,
  AI_SHAPE_INIT(4, 1, 768, 1, 1), AI_STRIDE_INIT(4, 1, 1, 768, 768),
  1, &gemm_41_scratch0_array, NULL)

/* Tensor #82 */
AI_TENSOR_OBJ_DECLARE(
  gemm_41_weights, AI_STATIC,
  82, 0x1,
  AI_SHAPE_INIT(4, 32, 1, 1, 64), AI_STRIDE_INIT(4, 1, 32, 2048, 2048),
  1, &gemm_41_weights_array, &gemm_41_weights_array_intq)

/* Tensor #83 */
AI_TENSOR_OBJ_DECLARE(
  gemm_42_bias, AI_STATIC,
  83, 0x0,
  AI_SHAPE_INIT(4, 1, 32, 1, 1), AI_STRIDE_INIT(4, 4, 4, 128, 128),
  1, &gemm_42_bias_array, NULL)

/* Tensor #84 */
AI_TENSOR_OBJ_DECLARE(
  gemm_42_output, AI_STATIC,
  84, 0x1,
  AI_SHAPE_INIT(4, 1, 32, 1, 5), AI_STRIDE_INIT(4, 1, 1, 32, 32),
  1, &gemm_42_output_array, &gemm_42_output_array_intq)

/* Tensor #85 */
AI_TENSOR_OBJ_DECLARE(
  gemm_42_scratch0, AI_STATIC,
  85, 0x0,
  AI_SHAPE_INIT(4, 1, 576, 1, 1), AI_STRIDE_INIT(4, 1, 1, 576, 576),
  1, &gemm_42_scratch0_array, NULL)

/* Tensor #86 */
AI_TENSOR_OBJ_DECLARE(
  gemm_42_weights, AI_STATIC,
  86, 0x1,
  AI_SHAPE_INIT(4, 64, 1, 1, 32), AI_STRIDE_INIT(4, 1, 64, 2048, 2048),
  1, &gemm_42_weights_array, &gemm_42_weights_array_intq)

/* Tensor #87 */
AI_TENSOR_OBJ_DECLARE(
  gemm_57_output, AI_STATIC,
  87, 0x1,
  AI_SHAPE_INIT(4, 1, 64, 1, 5), AI_STRIDE_INIT(4, 1, 1, 64, 64),
  1, &gemm_57_output_array, &gemm_57_output_array_intq)

/* Tensor #88 */
AI_TENSOR_OBJ_DECLARE(
  gemm_57_output0, AI_STATIC,
  88, 0x1,
  AI_SHAPE_INIT(4, 1, 32, 2, 5), AI_STRIDE_INIT(4, 1, 1, 32, 64),
  1, &gemm_57_output_array, &gemm_57_output_array_intq)

/* Tensor #89 */
AI_TENSOR_OBJ_DECLARE(
  gemm_57_scratch0, AI_STATIC,
  89, 0x0,
  AI_SHAPE_INIT(4, 1, 768, 1, 1), AI_STRIDE_INIT(4, 1, 1, 768, 768),
  1, &gemm_57_scratch0_array, NULL)

/* Tensor #90 */
AI_TENSOR_OBJ_DECLARE(
  gemm_57_weights, AI_STATIC,
  90, 0x1,
  AI_SHAPE_INIT(4, 32, 1, 1, 64), AI_STRIDE_INIT(4, 1, 32, 2048, 2048),
  1, &gemm_57_weights_array, &gemm_57_weights_array_intq)

/* Tensor #91 */
AI_TENSOR_OBJ_DECLARE(
  gemm_60_output, AI_STATIC,
  91, 0x1,
  AI_SHAPE_INIT(4, 1, 64, 1, 5), AI_STRIDE_INIT(4, 1, 1, 64, 64),
  1, &gemm_60_output_array, &gemm_60_output_array_intq)

/* Tensor #92 */
AI_TENSOR_OBJ_DECLARE(
  gemm_60_output0, AI_STATIC,
  92, 0x1,
  AI_SHAPE_INIT(4, 1, 32, 2, 5), AI_STRIDE_INIT(4, 1, 1, 32, 64),
  1, &gemm_60_output_array, &gemm_60_output_array_intq)

/* Tensor #93 */
AI_TENSOR_OBJ_DECLARE(
  gemm_60_scratch0, AI_STATIC,
  93, 0x0,
  AI_SHAPE_INIT(4, 1, 768, 1, 1), AI_STRIDE_INIT(4, 1, 1, 768, 768),
  1, &gemm_60_scratch0_array, NULL)

/* Tensor #94 */
AI_TENSOR_OBJ_DECLARE(
  gemm_60_weights, AI_STATIC,
  94, 0x1,
  AI_SHAPE_INIT(4, 32, 1, 1, 64), AI_STRIDE_INIT(4, 1, 32, 2048, 2048),
  1, &gemm_60_weights_array, &gemm_60_weights_array_intq)

/* Tensor #95 */
AI_TENSOR_OBJ_DECLARE(
  gemm_65_0_0_eltwise_66_conversion_output, AI_STATIC,
  95, 0x1,
  AI_SHAPE_INIT(4, 1, 5, 5, 2), AI_STRIDE_INIT(4, 1, 1, 5, 25),
  1, &gemm_65_0_0_eltwise_66_conversion_output_array, &gemm_65_0_0_eltwise_66_conversion_output_array_intq)

/* Tensor #96 */
AI_TENSOR_OBJ_DECLARE(
  gemm_65_bias, AI_STATIC,
  96, 0x1,
  AI_SHAPE_INIT(4, 1, 1, 1, 1), AI_STRIDE_INIT(4, 1, 1, 1, 1),
  1, &gemm_65_bias_array, &gemm_65_bias_array_intq)

/* Tensor #97 */
AI_TENSOR_OBJ_DECLARE(
  gemm_65_bias_0_2_gemm_65_conversion_output, AI_STATIC,
  97, 0x0,
  AI_SHAPE_INIT(4, 1, 1, 1, 1), AI_STRIDE_INIT(4, 4, 4, 4, 4),
  1, &gemm_65_bias_0_2_gemm_65_conversion_output_array, NULL)

/* Tensor #98 */
AI_TENSOR_OBJ_DECLARE(
  gemm_65_output, AI_STATIC,
  98, 0x0,
  AI_SHAPE_INIT(4, 1, 5, 5, 2), AI_STRIDE_INIT(4, 4, 4, 20, 100),
  1, &gemm_65_output_array, NULL)

/* Tensor #99 */
AI_TENSOR_OBJ_DECLARE(
  gemm_69_output, AI_STATIC,
  99, 0x1,
  AI_SHAPE_INIT(4, 1, 64, 1, 5), AI_STRIDE_INIT(4, 1, 1, 64, 64),
  1, &gemm_69_output_array, &gemm_69_output_array_intq)

/* Tensor #100 */
AI_TENSOR_OBJ_DECLARE(
  gemm_69_output0, AI_STATIC,
  100, 0x1,
  AI_SHAPE_INIT(4, 1, 32, 2, 5), AI_STRIDE_INIT(4, 1, 1, 32, 64),
  1, &gemm_69_output_array, &gemm_69_output_array_intq)

/* Tensor #101 */
AI_TENSOR_OBJ_DECLARE(
  gemm_69_scratch0, AI_STATIC,
  101, 0x0,
  AI_SHAPE_INIT(4, 1, 768, 1, 1), AI_STRIDE_INIT(4, 1, 1, 768, 768),
  1, &gemm_69_scratch0_array, NULL)

/* Tensor #102 */
AI_TENSOR_OBJ_DECLARE(
  gemm_69_weights, AI_STATIC,
  102, 0x1,
  AI_SHAPE_INIT(4, 32, 1, 1, 64), AI_STRIDE_INIT(4, 1, 32, 2048, 2048),
  1, &gemm_69_weights_array, &gemm_69_weights_array_intq)

/* Tensor #103 */
AI_TENSOR_OBJ_DECLARE(
  gemm_6_bias, AI_STATIC,
  103, 0x0,
  AI_SHAPE_INIT(4, 1, 64, 1, 1), AI_STRIDE_INIT(4, 4, 4, 256, 256),
  1, &gemm_6_bias_array, NULL)

/* Tensor #104 */
AI_TENSOR_OBJ_DECLARE(
  gemm_6_output, AI_STATIC,
  104, 0x1,
  AI_SHAPE_INIT(4, 1, 64, 1, 5), AI_STRIDE_INIT(4, 1, 1, 64, 64),
  1, &gemm_6_output_array, &gemm_6_output_array_intq)

/* Tensor #105 */
AI_TENSOR_OBJ_DECLARE(
  gemm_6_output0, AI_STATIC,
  105, 0x1,
  AI_SHAPE_INIT(4, 1, 32, 2, 5), AI_STRIDE_INIT(4, 1, 1, 32, 64),
  1, &gemm_6_output_array, &gemm_6_output_array_intq)

/* Tensor #106 */
AI_TENSOR_OBJ_DECLARE(
  gemm_6_scratch0, AI_STATIC,
  106, 0x0,
  AI_SHAPE_INIT(4, 1, 768, 1, 1), AI_STRIDE_INIT(4, 1, 1, 768, 768),
  1, &gemm_6_scratch0_array, NULL)

/* Tensor #107 */
AI_TENSOR_OBJ_DECLARE(
  gemm_6_weights, AI_STATIC,
  107, 0x1,
  AI_SHAPE_INIT(4, 32, 1, 1, 64), AI_STRIDE_INIT(4, 1, 32, 2048, 2048),
  1, &gemm_6_weights_array, &gemm_6_weights_array_intq)

/* Tensor #108 */
AI_TENSOR_OBJ_DECLARE(
  gemm_73_0_0_transpose_75_conversion_output, AI_STATIC,
  108, 0x1,
  AI_SHAPE_INIT(4, 1, 32, 5, 2), AI_STRIDE_INIT(4, 1, 1, 32, 160),
  1, &gemm_73_0_0_transpose_75_conversion_output_array, &gemm_73_0_0_transpose_75_conversion_output_array_intq)

/* Tensor #109 */
AI_TENSOR_OBJ_DECLARE(
  gemm_73_bias, AI_STATIC,
  109, 0x1,
  AI_SHAPE_INIT(4, 1, 1, 1, 1), AI_STRIDE_INIT(4, 1, 1, 1, 1),
  1, &gemm_73_bias_array, &gemm_73_bias_array_intq)

/* Tensor #110 */
AI_TENSOR_OBJ_DECLARE(
  gemm_73_bias_0_conversion_output, AI_STATIC,
  110, 0x0,
  AI_SHAPE_INIT(4, 1, 1, 1, 1), AI_STRIDE_INIT(4, 4, 4, 4, 4),
  1, &gemm_73_bias_0_conversion_output_array, NULL)

/* Tensor #111 */
AI_TENSOR_OBJ_DECLARE(
  gemm_73_output, AI_STATIC,
  111, 0x0,
  AI_SHAPE_INIT(4, 1, 32, 5, 2), AI_STRIDE_INIT(4, 4, 4, 128, 640),
  1, &gemm_73_output_array, NULL)

/* Tensor #112 */
AI_TENSOR_OBJ_DECLARE(
  gemm_77_bias, AI_STATIC,
  112, 0x0,
  AI_SHAPE_INIT(4, 1, 32, 1, 1), AI_STRIDE_INIT(4, 4, 4, 128, 128),
  1, &gemm_77_bias_array, NULL)

/* Tensor #113 */
AI_TENSOR_OBJ_DECLARE(
  gemm_77_output, AI_STATIC,
  113, 0x1,
  AI_SHAPE_INIT(4, 1, 32, 1, 5), AI_STRIDE_INIT(4, 1, 1, 32, 32),
  1, &gemm_77_output_array, &gemm_77_output_array_intq)

/* Tensor #114 */
AI_TENSOR_OBJ_DECLARE(
  gemm_77_scratch0, AI_STATIC,
  114, 0x0,
  AI_SHAPE_INIT(4, 1, 576, 1, 1), AI_STRIDE_INIT(4, 1, 1, 576, 576),
  1, &gemm_77_scratch0_array, NULL)

/* Tensor #115 */
AI_TENSOR_OBJ_DECLARE(
  gemm_77_weights, AI_STATIC,
  115, 0x1,
  AI_SHAPE_INIT(4, 64, 1, 1, 32), AI_STRIDE_INIT(4, 1, 64, 2048, 2048),
  1, &gemm_77_weights_array, &gemm_77_weights_array_intq)

/* Tensor #116 */
AI_TENSOR_OBJ_DECLARE(
  gemm_92_bias, AI_STATIC,
  116, 0x0,
  AI_SHAPE_INIT(4, 1, 64, 1, 1), AI_STRIDE_INIT(4, 4, 4, 256, 256),
  1, &gemm_92_bias_array, NULL)

/* Tensor #117 */
AI_TENSOR_OBJ_DECLARE(
  gemm_92_output, AI_STATIC,
  117, 0x1,
  AI_SHAPE_INIT(4, 1, 64, 1, 5), AI_STRIDE_INIT(4, 1, 1, 64, 64),
  1, &gemm_92_output_array, &gemm_92_output_array_intq)

/* Tensor #118 */
AI_TENSOR_OBJ_DECLARE(
  gemm_92_scratch0, AI_STATIC,
  118, 0x0,
  AI_SHAPE_INIT(4, 1, 768, 1, 1), AI_STRIDE_INIT(4, 1, 1, 768, 768),
  1, &gemm_92_scratch0_array, NULL)

/* Tensor #119 */
AI_TENSOR_OBJ_DECLARE(
  gemm_92_weights, AI_STATIC,
  119, 0x1,
  AI_SHAPE_INIT(4, 32, 1, 1, 64), AI_STRIDE_INIT(4, 1, 32, 2048, 2048),
  1, &gemm_92_weights_array, &gemm_92_weights_array_intq)

/* Tensor #120 */
AI_TENSOR_OBJ_DECLARE(
  gemm_93_bias, AI_STATIC,
  120, 0x0,
  AI_SHAPE_INIT(4, 1, 32, 1, 1), AI_STRIDE_INIT(4, 4, 4, 128, 128),
  1, &gemm_93_bias_array, NULL)

/* Tensor #121 */
AI_TENSOR_OBJ_DECLARE(
  gemm_93_output, AI_STATIC,
  121, 0x1,
  AI_SHAPE_INIT(4, 1, 32, 1, 5), AI_STRIDE_INIT(4, 1, 1, 32, 32),
  1, &gemm_93_output_array, &gemm_93_output_array_intq)

/* Tensor #122 */
AI_TENSOR_OBJ_DECLARE(
  gemm_93_scratch0, AI_STATIC,
  122, 0x0,
  AI_SHAPE_INIT(4, 1, 576, 1, 1), AI_STRIDE_INIT(4, 1, 1, 576, 576),
  1, &gemm_93_scratch0_array, NULL)

/* Tensor #123 */
AI_TENSOR_OBJ_DECLARE(
  gemm_93_weights, AI_STATIC,
  123, 0x1,
  AI_SHAPE_INIT(4, 64, 1, 1, 32), AI_STRIDE_INIT(4, 1, 64, 2048, 2048),
  1, &gemm_93_weights_array, &gemm_93_weights_array_intq)

/* Tensor #124 */
AI_TENSOR_OBJ_DECLARE(
  gemm_9_output, AI_STATIC,
  124, 0x1,
  AI_SHAPE_INIT(4, 1, 64, 1, 5), AI_STRIDE_INIT(4, 1, 1, 64, 64),
  1, &gemm_9_output_array, &gemm_9_output_array_intq)

/* Tensor #125 */
AI_TENSOR_OBJ_DECLARE(
  gemm_9_output0, AI_STATIC,
  125, 0x1,
  AI_SHAPE_INIT(4, 1, 32, 2, 5), AI_STRIDE_INIT(4, 1, 1, 32, 64),
  1, &gemm_9_output_array, &gemm_9_output_array_intq)

/* Tensor #126 */
AI_TENSOR_OBJ_DECLARE(
  gemm_9_scratch0, AI_STATIC,
  126, 0x0,
  AI_SHAPE_INIT(4, 1, 768, 1, 1), AI_STRIDE_INIT(4, 1, 1, 768, 768),
  1, &gemm_9_scratch0_array, NULL)

/* Tensor #127 */
AI_TENSOR_OBJ_DECLARE(
  gemm_9_weights, AI_STATIC,
  127, 0x1,
  AI_SHAPE_INIT(4, 32, 1, 1, 64), AI_STRIDE_INIT(4, 1, 32, 2048, 2048),
  1, &gemm_9_weights_array, &gemm_9_weights_array_intq)

/* Tensor #128 */
AI_TENSOR_OBJ_DECLARE(
  nl_102_output, AI_STATIC,
  128, 0x1,
  AI_SHAPE_INIT(4, 1, 1, 1, 5), AI_STRIDE_INIT(4, 1, 1, 1, 1),
  1, &nl_102_output_array, &nl_102_output_array_intq)

/* Tensor #129 */
AI_TENSOR_OBJ_DECLARE(
  nl_110_output, AI_STATIC,
  129, 0x1,
  AI_SHAPE_INIT(4, 1, 100, 1, 1), AI_STRIDE_INIT(4, 1, 1, 100, 100),
  1, &nl_110_output_array, &nl_110_output_array_intq)

/* Tensor #130 */
AI_TENSOR_OBJ_DECLARE(
  nl_110_scratch0, AI_STATIC,
  130, 0x0,
  AI_SHAPE_INIT(4, 1, 256, 1, 1), AI_STRIDE_INIT(4, 4, 4, 1024, 1024),
  1, &nl_110_scratch0_array, NULL)

/* Tensor #131 */
AI_TENSOR_OBJ_DECLARE(
  nl_17_0_0_gemm_22_conversion_output, AI_STATIC,
  131, 0x0,
  AI_SHAPE_INIT(4, 1, 5, 5, 2), AI_STRIDE_INIT(4, 4, 4, 20, 100),
  1, &nl_17_0_0_gemm_22_conversion_output_array, NULL)

/* Tensor #132 */
AI_TENSOR_OBJ_DECLARE(
  nl_17_output, AI_STATIC,
  132, 0x1,
  AI_SHAPE_INIT(4, 1, 5, 5, 2), AI_STRIDE_INIT(4, 1, 1, 5, 25),
  1, &nl_17_output_array, &nl_17_output_array_intq)

/* Tensor #133 */
AI_TENSOR_OBJ_DECLARE(
  nl_17_scratch0, AI_STATIC,
  133, 0x0,
  AI_SHAPE_INIT(4, 1, 256, 1, 1), AI_STRIDE_INIT(4, 4, 4, 1024, 1024),
  1, &nl_17_scratch0_array, NULL)

/* Tensor #134 */
AI_TENSOR_OBJ_DECLARE(
  nl_30_output, AI_STATIC,
  134, 0x0,
  AI_SHAPE_INIT(4, 1, 1, 1, 5), AI_STRIDE_INIT(4, 4, 4, 4, 4),
  1, &nl_30_output_array, NULL)

/* Tensor #135 */
AI_TENSOR_OBJ_DECLARE(
  nl_35_output, AI_STATIC,
  135, 0x1,
  AI_SHAPE_INIT(4, 1, 1, 1, 5), AI_STRIDE_INIT(4, 1, 1, 1, 1),
  1, &nl_35_output_array, &nl_35_output_array_intq)

/* Tensor #136 */
AI_TENSOR_OBJ_DECLARE(
  nl_46_output, AI_STATIC,
  136, 0x0,
  AI_SHAPE_INIT(4, 1, 1, 1, 5), AI_STRIDE_INIT(4, 4, 4, 4, 4),
  1, &nl_46_output_array, NULL)

/* Tensor #137 */
AI_TENSOR_OBJ_DECLARE(
  nl_51_output, AI_STATIC,
  137, 0x1,
  AI_SHAPE_INIT(4, 1, 1, 1, 5), AI_STRIDE_INIT(4, 1, 1, 1, 1),
  1, &nl_51_output_array, &nl_51_output_array_intq)

/* Tensor #138 */
AI_TENSOR_OBJ_DECLARE(
  nl_68_0_0_gemm_73_conversion_output, AI_STATIC,
  138, 0x0,
  AI_SHAPE_INIT(4, 1, 5, 5, 2), AI_STRIDE_INIT(4, 4, 4, 20, 100),
  1, &nl_68_0_0_gemm_73_conversion_output_array, NULL)

/* Tensor #139 */
AI_TENSOR_OBJ_DECLARE(
  nl_68_output, AI_STATIC,
  139, 0x1,
  AI_SHAPE_INIT(4, 1, 5, 5, 2), AI_STRIDE_INIT(4, 1, 1, 5, 25),
  1, &nl_68_output_array, &nl_68_output_array_intq)

/* Tensor #140 */
AI_TENSOR_OBJ_DECLARE(
  nl_68_scratch0, AI_STATIC,
  140, 0x0,
  AI_SHAPE_INIT(4, 1, 256, 1, 1), AI_STRIDE_INIT(4, 4, 4, 1024, 1024),
  1, &nl_68_scratch0_array, NULL)

/* Tensor #141 */
AI_TENSOR_OBJ_DECLARE(
  nl_81_output, AI_STATIC,
  141, 0x0,
  AI_SHAPE_INIT(4, 1, 1, 1, 5), AI_STRIDE_INIT(4, 4, 4, 4, 4),
  1, &nl_81_output_array, NULL)

/* Tensor #142 */
AI_TENSOR_OBJ_DECLARE(
  nl_86_output, AI_STATIC,
  142, 0x1,
  AI_SHAPE_INIT(4, 1, 1, 1, 5), AI_STRIDE_INIT(4, 1, 1, 1, 1),
  1, &nl_86_output_array, &nl_86_output_array_intq)

/* Tensor #143 */
AI_TENSOR_OBJ_DECLARE(
  nl_97_output, AI_STATIC,
  143, 0x0,
  AI_SHAPE_INIT(4, 1, 1, 1, 5), AI_STRIDE_INIT(4, 4, 4, 4, 4),
  1, &nl_97_output_array, NULL)

/* Tensor #144 */
AI_TENSOR_OBJ_DECLARE(
  reduce_100_Mul_0_0_eltwise_101_conversion_output, AI_STATIC,
  144, 0x1,
  AI_SHAPE_INIT(4, 1, 1, 1, 5), AI_STRIDE_INIT(4, 1, 1, 1, 1),
  1, &reduce_100_Mul_0_0_eltwise_101_conversion_output_array, &reduce_100_Mul_0_0_eltwise_101_conversion_output_array_intq)

/* Tensor #145 */
AI_TENSOR_OBJ_DECLARE(
  reduce_100_Mul_output, AI_STATIC,
  145, 0x0,
  AI_SHAPE_INIT(4, 1, 1, 1, 5), AI_STRIDE_INIT(4, 4, 4, 4, 4),
  1, &reduce_100_Mul_output_array, NULL)

/* Tensor #146 */
AI_TENSOR_OBJ_DECLARE(
  reduce_100_output, AI_STATIC,
  146, 0x0,
  AI_SHAPE_INIT(4, 1, 1, 1, 5), AI_STRIDE_INIT(4, 4, 4, 4, 4),
  1, &reduce_100_output_array, NULL)

/* Tensor #147 */
AI_TENSOR_OBJ_DECLARE(
  reduce_28_Mul_0_0_conversion_29_conversion_0_1_eltwise_32_conversion_output, AI_STATIC,
  147, 0x0,
  AI_SHAPE_INIT(4, 1, 1, 1, 5), AI_STRIDE_INIT(4, 4, 4, 4, 4),
  1, &reduce_28_Mul_0_0_conversion_29_conversion_0_1_eltwise_32_conversion_output_array, NULL)

/* Tensor #148 */
AI_TENSOR_OBJ_DECLARE(
  reduce_28_Mul_0_0_conversion_29_conversion_output, AI_STATIC,
  148, 0x1,
  AI_SHAPE_INIT(4, 1, 1, 1, 5), AI_STRIDE_INIT(4, 1, 1, 1, 1),
  1, &reduce_28_Mul_0_0_conversion_29_conversion_output_array, &reduce_28_Mul_0_0_conversion_29_conversion_output_array_intq)

/* Tensor #149 */
AI_TENSOR_OBJ_DECLARE(
  reduce_28_Mul_bias, AI_STATIC,
  149, 0x0,
  AI_SHAPE_INIT(4, 1, 1, 1, 1), AI_STRIDE_INIT(4, 4, 4, 4, 4),
  1, &reduce_28_Mul_bias_array, NULL)

/* Tensor #150 */
AI_TENSOR_OBJ_DECLARE(
  reduce_28_Mul_output, AI_STATIC,
  150, 0x0,
  AI_SHAPE_INIT(4, 1, 1, 1, 5), AI_STRIDE_INIT(4, 4, 4, 4, 4),
  1, &reduce_28_Mul_output_array, NULL)

/* Tensor #151 */
AI_TENSOR_OBJ_DECLARE(
  reduce_28_Mul_scale, AI_STATIC,
  151, 0x0,
  AI_SHAPE_INIT(4, 1, 1, 1, 1), AI_STRIDE_INIT(4, 4, 4, 4, 4),
  1, &reduce_28_Mul_scale_array, NULL)

/* Tensor #152 */
AI_TENSOR_OBJ_DECLARE(
  reduce_28_output, AI_STATIC,
  152, 0x0,
  AI_SHAPE_INIT(4, 1, 1, 1, 5), AI_STRIDE_INIT(4, 4, 4, 4, 4),
  1, &reduce_28_output_array, NULL)

/* Tensor #153 */
AI_TENSOR_OBJ_DECLARE(
  reduce_33_Mul_0_0_eltwise_34_conversion_output, AI_STATIC,
  153, 0x1,
  AI_SHAPE_INIT(4, 1, 1, 1, 5), AI_STRIDE_INIT(4, 1, 1, 1, 1),
  1, &reduce_33_Mul_0_0_eltwise_34_conversion_output_array, &reduce_33_Mul_0_0_eltwise_34_conversion_output_array_intq)

/* Tensor #154 */
AI_TENSOR_OBJ_DECLARE(
  reduce_33_Mul_output, AI_STATIC,
  154, 0x0,
  AI_SHAPE_INIT(4, 1, 1, 1, 5), AI_STRIDE_INIT(4, 4, 4, 4, 4),
  1, &reduce_33_Mul_output_array, NULL)

/* Tensor #155 */
AI_TENSOR_OBJ_DECLARE(
  reduce_33_output, AI_STATIC,
  155, 0x0,
  AI_SHAPE_INIT(4, 1, 1, 1, 5), AI_STRIDE_INIT(4, 4, 4, 4, 4),
  1, &reduce_33_output_array, NULL)

/* Tensor #156 */
AI_TENSOR_OBJ_DECLARE(
  reduce_44_Mul_0_0_conversion_45_conversion_0_1_eltwise_48_conversion_output, AI_STATIC,
  156, 0x0,
  AI_SHAPE_INIT(4, 1, 1, 1, 5), AI_STRIDE_INIT(4, 4, 4, 4, 4),
  1, &reduce_44_Mul_0_0_conversion_45_conversion_0_1_eltwise_48_conversion_output_array, NULL)

/* Tensor #157 */
AI_TENSOR_OBJ_DECLARE(
  reduce_44_Mul_0_0_conversion_45_conversion_output, AI_STATIC,
  157, 0x1,
  AI_SHAPE_INIT(4, 1, 1, 1, 5), AI_STRIDE_INIT(4, 1, 1, 1, 1),
  1, &reduce_44_Mul_0_0_conversion_45_conversion_output_array, &reduce_44_Mul_0_0_conversion_45_conversion_output_array_intq)

/* Tensor #158 */
AI_TENSOR_OBJ_DECLARE(
  reduce_44_Mul_output, AI_STATIC,
  158, 0x0,
  AI_SHAPE_INIT(4, 1, 1, 1, 5), AI_STRIDE_INIT(4, 4, 4, 4, 4),
  1, &reduce_44_Mul_output_array, NULL)

/* Tensor #159 */
AI_TENSOR_OBJ_DECLARE(
  reduce_44_output, AI_STATIC,
  159, 0x0,
  AI_SHAPE_INIT(4, 1, 1, 1, 5), AI_STRIDE_INIT(4, 4, 4, 4, 4),
  1, &reduce_44_output_array, NULL)

/* Tensor #160 */
AI_TENSOR_OBJ_DECLARE(
  reduce_49_Mul_0_0_eltwise_50_conversion_output, AI_STATIC,
  160, 0x1,
  AI_SHAPE_INIT(4, 1, 1, 1, 5), AI_STRIDE_INIT(4, 1, 1, 1, 1),
  1, &reduce_49_Mul_0_0_eltwise_50_conversion_output_array, &reduce_49_Mul_0_0_eltwise_50_conversion_output_array_intq)

/* Tensor #161 */
AI_TENSOR_OBJ_DECLARE(
  reduce_49_Mul_output, AI_STATIC,
  161, 0x0,
  AI_SHAPE_INIT(4, 1, 1, 1, 5), AI_STRIDE_INIT(4, 4, 4, 4, 4),
  1, &reduce_49_Mul_output_array, NULL)

/* Tensor #162 */
AI_TENSOR_OBJ_DECLARE(
  reduce_49_output, AI_STATIC,
  162, 0x0,
  AI_SHAPE_INIT(4, 1, 1, 1, 5), AI_STRIDE_INIT(4, 4, 4, 4, 4),
  1, &reduce_49_output_array, NULL)

/* Tensor #163 */
AI_TENSOR_OBJ_DECLARE(
  reduce_79_Mul_0_0_conversion_80_conversion_0_1_eltwise_83_conversion_output, AI_STATIC,
  163, 0x0,
  AI_SHAPE_INIT(4, 1, 1, 1, 5), AI_STRIDE_INIT(4, 4, 4, 4, 4),
  1, &reduce_79_Mul_0_0_conversion_80_conversion_0_1_eltwise_83_conversion_output_array, NULL)

/* Tensor #164 */
AI_TENSOR_OBJ_DECLARE(
  reduce_79_Mul_0_0_conversion_80_conversion_output, AI_STATIC,
  164, 0x1,
  AI_SHAPE_INIT(4, 1, 1, 1, 5), AI_STRIDE_INIT(4, 1, 1, 1, 1),
  1, &reduce_79_Mul_0_0_conversion_80_conversion_output_array, &reduce_79_Mul_0_0_conversion_80_conversion_output_array_intq)

/* Tensor #165 */
AI_TENSOR_OBJ_DECLARE(
  reduce_79_Mul_output, AI_STATIC,
  165, 0x0,
  AI_SHAPE_INIT(4, 1, 1, 1, 5), AI_STRIDE_INIT(4, 4, 4, 4, 4),
  1, &reduce_79_Mul_output_array, NULL)

/* Tensor #166 */
AI_TENSOR_OBJ_DECLARE(
  reduce_79_output, AI_STATIC,
  166, 0x0,
  AI_SHAPE_INIT(4, 1, 1, 1, 5), AI_STRIDE_INIT(4, 4, 4, 4, 4),
  1, &reduce_79_output_array, NULL)

/* Tensor #167 */
AI_TENSOR_OBJ_DECLARE(
  reduce_84_Mul_0_0_eltwise_85_conversion_output, AI_STATIC,
  167, 0x1,
  AI_SHAPE_INIT(4, 1, 1, 1, 5), AI_STRIDE_INIT(4, 1, 1, 1, 1),
  1, &reduce_84_Mul_0_0_eltwise_85_conversion_output_array, &reduce_84_Mul_0_0_eltwise_85_conversion_output_array_intq)

/* Tensor #168 */
AI_TENSOR_OBJ_DECLARE(
  reduce_84_Mul_output, AI_STATIC,
  168, 0x0,
  AI_SHAPE_INIT(4, 1, 1, 1, 5), AI_STRIDE_INIT(4, 4, 4, 4, 4),
  1, &reduce_84_Mul_output_array, NULL)

/* Tensor #169 */
AI_TENSOR_OBJ_DECLARE(
  reduce_84_output, AI_STATIC,
  169, 0x0,
  AI_SHAPE_INIT(4, 1, 1, 1, 5), AI_STRIDE_INIT(4, 4, 4, 4, 4),
  1, &reduce_84_output_array, NULL)

/* Tensor #170 */
AI_TENSOR_OBJ_DECLARE(
  reduce_95_Mul_0_0_conversion_96_conversion_0_1_eltwise_99_conversion_output, AI_STATIC,
  170, 0x0,
  AI_SHAPE_INIT(4, 1, 1, 1, 5), AI_STRIDE_INIT(4, 4, 4, 4, 4),
  1, &reduce_95_Mul_0_0_conversion_96_conversion_0_1_eltwise_99_conversion_output_array, NULL)

/* Tensor #171 */
AI_TENSOR_OBJ_DECLARE(
  reduce_95_Mul_0_0_conversion_96_conversion_output, AI_STATIC,
  171, 0x1,
  AI_SHAPE_INIT(4, 1, 1, 1, 5), AI_STRIDE_INIT(4, 1, 1, 1, 1),
  1, &reduce_95_Mul_0_0_conversion_96_conversion_output_array, &reduce_95_Mul_0_0_conversion_96_conversion_output_array_intq)

/* Tensor #172 */
AI_TENSOR_OBJ_DECLARE(
  reduce_95_Mul_output, AI_STATIC,
  172, 0x0,
  AI_SHAPE_INIT(4, 1, 1, 1, 5), AI_STRIDE_INIT(4, 4, 4, 4, 4),
  1, &reduce_95_Mul_output_array, NULL)

/* Tensor #173 */
AI_TENSOR_OBJ_DECLARE(
  reduce_95_output, AI_STATIC,
  173, 0x0,
  AI_SHAPE_INIT(4, 1, 1, 1, 5), AI_STRIDE_INIT(4, 4, 4, 4, 4),
  1, &reduce_95_output_array, NULL)

/* Tensor #174 */
AI_TENSOR_OBJ_DECLARE(
  serving_default_keras_tensor_760_output, AI_STATIC,
  174, 0x1,
  AI_SHAPE_INIT(4, 1, 5, 1, 1), AI_STRIDE_INIT(4, 1, 1, 5, 5),
  1, &serving_default_keras_tensor_760_output_array, &serving_default_keras_tensor_760_output_array_intq)

/* Tensor #175 */
AI_TENSOR_OBJ_DECLARE(
  slice_108_gather_0_output, AI_STATIC,
  175, 0x1,
  AI_SHAPE_INIT(4, 1, 32, 1, 1), AI_STRIDE_INIT(4, 1, 1, 32, 32),
  1, &slice_108_gather_0_output_array, &slice_108_gather_0_output_array_intq)

/* Tensor #176 */
AI_TENSOR_OBJ_DECLARE(
  slice_108_gather_0_placeholder, AI_STATIC,
  176, 0x0,
  AI_SHAPE_INIT(4, 1, 1, 1, 1), AI_STRIDE_INIT(4, 4, 4, 4, 4),
  1, &slice_108_gather_0_placeholder_array, NULL)

/* Tensor #177 */
AI_TENSOR_OBJ_DECLARE(
  tfl_pseudo_qconst12, AI_STATIC,
  177, 0x1,
  AI_SHAPE_INIT(4, 1, 32, 2, 1), AI_STRIDE_INIT(4, 1, 1, 32, 64),
  1, &tfl_pseudo_qconst12_array, &tfl_pseudo_qconst12_array_intq)

/* Tensor #178 */
AI_TENSOR_OBJ_DECLARE(
  tfl_pseudo_qconst14, AI_STATIC,
  178, 0x1,
  AI_SHAPE_INIT(4, 1, 32, 2, 1), AI_STRIDE_INIT(4, 1, 1, 32, 64),
  1, &tfl_pseudo_qconst14_array, &tfl_pseudo_qconst14_array_intq)

/* Tensor #179 */
AI_TENSOR_OBJ_DECLARE(
  tfl_pseudo_qconst16, AI_STATIC,
  179, 0x1,
  AI_SHAPE_INIT(4, 1, 32, 2, 1), AI_STRIDE_INIT(4, 1, 1, 32, 64),
  1, &tfl_pseudo_qconst16_array, &tfl_pseudo_qconst16_array_intq)

/* Tensor #180 */
AI_TENSOR_OBJ_DECLARE(
  tfl_pseudo_qconst18, AI_STATIC,
  180, 0x1,
  AI_SHAPE_INIT(4, 1, 32, 1, 1), AI_STRIDE_INIT(4, 1, 1, 32, 32),
  1, &tfl_pseudo_qconst18_array, &tfl_pseudo_qconst18_array_intq)

/* Tensor #181 */
AI_TENSOR_OBJ_DECLARE(
  tfl_pseudo_qconst19, AI_STATIC,
  181, 0x1,
  AI_SHAPE_INIT(4, 1, 32, 1, 1), AI_STRIDE_INIT(4, 1, 1, 32, 32),
  1, &tfl_pseudo_qconst19_array, &tfl_pseudo_qconst19_array_intq)

/* Tensor #182 */
AI_TENSOR_OBJ_DECLARE(
  tfl_pseudo_qconst2, AI_STATIC,
  182, 0x1,
  AI_SHAPE_INIT(4, 1, 32, 1, 1), AI_STRIDE_INIT(4, 1, 1, 32, 32),
  1, &tfl_pseudo_qconst2_array, &tfl_pseudo_qconst2_array_intq)

/* Tensor #183 */
AI_TENSOR_OBJ_DECLARE(
  tfl_pseudo_qconst24, AI_STATIC,
  183, 0x1,
  AI_SHAPE_INIT(4, 1, 32, 1, 1), AI_STRIDE_INIT(4, 1, 1, 32, 32),
  1, &tfl_pseudo_qconst24_array, &tfl_pseudo_qconst24_array_intq)

/* Tensor #184 */
AI_TENSOR_OBJ_DECLARE(
  tfl_pseudo_qconst25, AI_STATIC,
  184, 0x1,
  AI_SHAPE_INIT(4, 1, 32, 1, 1), AI_STRIDE_INIT(4, 1, 1, 32, 32),
  1, &tfl_pseudo_qconst25_array, &tfl_pseudo_qconst25_array_intq)

/* Tensor #185 */
AI_TENSOR_OBJ_DECLARE(
  tfl_pseudo_qconst26, AI_STATIC,
  185, 0x1,
  AI_SHAPE_INIT(4, 1, 1, 1, 1), AI_STRIDE_INIT(4, 1, 1, 1, 1),
  1, &tfl_pseudo_qconst26_array, &tfl_pseudo_qconst26_array_intq)

/* Tensor #186 */
AI_TENSOR_OBJ_DECLARE(
  tfl_pseudo_qconst29, AI_STATIC,
  186, 0x1,
  AI_SHAPE_INIT(4, 1, 32, 2, 1), AI_STRIDE_INIT(4, 1, 1, 32, 64),
  1, &tfl_pseudo_qconst29_array, &tfl_pseudo_qconst29_array_intq)

/* Tensor #187 */
AI_TENSOR_OBJ_DECLARE(
  tfl_pseudo_qconst3, AI_STATIC,
  187, 0x1,
  AI_SHAPE_INIT(4, 1, 32, 1, 1), AI_STRIDE_INIT(4, 1, 1, 32, 32),
  1, &tfl_pseudo_qconst3_array, &tfl_pseudo_qconst3_array_intq)

/* Tensor #188 */
AI_TENSOR_OBJ_DECLARE(
  tfl_pseudo_qconst31, AI_STATIC,
  188, 0x1,
  AI_SHAPE_INIT(4, 1, 1, 1, 1), AI_STRIDE_INIT(4, 1, 1, 1, 1),
  1, &tfl_pseudo_qconst31_array, &tfl_pseudo_qconst31_array_intq)

/* Tensor #189 */
AI_TENSOR_OBJ_DECLARE(
  tfl_pseudo_qconst32, AI_STATIC,
  189, 0x1,
  AI_SHAPE_INIT(4, 1, 32, 2, 1), AI_STRIDE_INIT(4, 1, 1, 32, 64),
  1, &tfl_pseudo_qconst32_array, &tfl_pseudo_qconst32_array_intq)

/* Tensor #190 */
AI_TENSOR_OBJ_DECLARE(
  tfl_pseudo_qconst34, AI_STATIC,
  190, 0x1,
  AI_SHAPE_INIT(4, 1, 32, 2, 1), AI_STRIDE_INIT(4, 1, 1, 32, 64),
  1, &tfl_pseudo_qconst34_array, &tfl_pseudo_qconst34_array_intq)

/* Tensor #191 */
AI_TENSOR_OBJ_DECLARE(
  tfl_pseudo_qconst36, AI_STATIC,
  191, 0x1,
  AI_SHAPE_INIT(4, 1, 32, 1, 100), AI_STRIDE_INIT(4, 1, 1, 32, 32),
  1, &tfl_pseudo_qconst36_array, &tfl_pseudo_qconst36_array_intq)

/* Tensor #192 */
AI_TENSOR_OBJ_DECLARE(
  tfl_pseudo_qconst8, AI_STATIC,
  192, 0x1,
  AI_SHAPE_INIT(4, 1, 32, 1, 1), AI_STRIDE_INIT(4, 1, 1, 32, 32),
  1, &tfl_pseudo_qconst8_array, &tfl_pseudo_qconst8_array_intq)

/* Tensor #193 */
AI_TENSOR_OBJ_DECLARE(
  tfl_pseudo_qconst9, AI_STATIC,
  193, 0x1,
  AI_SHAPE_INIT(4, 1, 32, 1, 1), AI_STRIDE_INIT(4, 1, 1, 32, 32),
  1, &tfl_pseudo_qconst9_array, &tfl_pseudo_qconst9_array_intq)

/* Tensor #194 */
AI_TENSOR_OBJ_DECLARE(
  transpose_12_0_0_gemm_14_conversion_output, AI_STATIC,
  194, 0x0,
  AI_SHAPE_INIT(4, 1, 32, 5, 2), AI_STRIDE_INIT(4, 4, 4, 128, 640),
  1, &transpose_12_0_0_gemm_14_conversion_output_array, NULL)

/* Tensor #195 */
AI_TENSOR_OBJ_DECLARE(
  transpose_12_output, AI_STATIC,
  195, 0x1,
  AI_SHAPE_INIT(4, 1, 32, 5, 2), AI_STRIDE_INIT(4, 1, 1, 32, 160),
  1, &transpose_12_output_array, &transpose_12_output_array_intq)

/* Tensor #196 */
AI_TENSOR_OBJ_DECLARE(
  transpose_13_0_1_gemm_14_conversion_output, AI_STATIC,
  196, 0x0,
  AI_SHAPE_INIT(4, 1, 5, 32, 2), AI_STRIDE_INIT(4, 4, 4, 20, 640),
  1, &transpose_13_0_1_gemm_14_conversion_output_array, NULL)

/* Tensor #197 */
AI_TENSOR_OBJ_DECLARE(
  transpose_13_output, AI_STATIC,
  197, 0x1,
  AI_SHAPE_INIT(4, 1, 5, 32, 2), AI_STRIDE_INIT(4, 1, 1, 5, 160),
  1, &transpose_13_output_array, &transpose_13_output_array_intq)

/* Tensor #198 */
AI_TENSOR_OBJ_DECLARE(
  transpose_21_0_1_gemm_22_conversion_output, AI_STATIC,
  198, 0x0,
  AI_SHAPE_INIT(4, 1, 32, 5, 2), AI_STRIDE_INIT(4, 4, 4, 128, 640),
  1, &transpose_21_0_1_gemm_22_conversion_output_array, NULL)

/* Tensor #199 */
AI_TENSOR_OBJ_DECLARE(
  transpose_21_output, AI_STATIC,
  199, 0x1,
  AI_SHAPE_INIT(4, 1, 32, 5, 2), AI_STRIDE_INIT(4, 1, 1, 32, 160),
  1, &transpose_21_output_array, &transpose_21_output_array_intq)

/* Tensor #200 */
AI_TENSOR_OBJ_DECLARE(
  transpose_24_output, AI_STATIC,
  200, 0x1,
  AI_SHAPE_INIT(4, 1, 32, 2, 5), AI_STRIDE_INIT(4, 1, 1, 32, 64),
  1, &transpose_24_output_array, &transpose_24_output_array_intq)

/* Tensor #201 */
AI_TENSOR_OBJ_DECLARE(
  transpose_24_output0, AI_STATIC,
  201, 0x1,
  AI_SHAPE_INIT(4, 1, 64, 1, 5), AI_STRIDE_INIT(4, 1, 1, 64, 64),
  1, &transpose_24_output_array, &transpose_24_output_array_intq)

/* Tensor #202 */
AI_TENSOR_OBJ_DECLARE(
  transpose_63_0_0_gemm_65_conversion_output, AI_STATIC,
  202, 0x0,
  AI_SHAPE_INIT(4, 1, 32, 5, 2), AI_STRIDE_INIT(4, 4, 4, 128, 640),
  1, &transpose_63_0_0_gemm_65_conversion_output_array, NULL)

/* Tensor #203 */
AI_TENSOR_OBJ_DECLARE(
  transpose_63_output, AI_STATIC,
  203, 0x1,
  AI_SHAPE_INIT(4, 1, 32, 5, 2), AI_STRIDE_INIT(4, 1, 1, 32, 160),
  1, &transpose_63_output_array, &transpose_63_output_array_intq)

/* Tensor #204 */
AI_TENSOR_OBJ_DECLARE(
  transpose_64_0_1_gemm_65_conversion_output, AI_STATIC,
  204, 0x0,
  AI_SHAPE_INIT(4, 1, 5, 32, 2), AI_STRIDE_INIT(4, 4, 4, 20, 640),
  1, &transpose_64_0_1_gemm_65_conversion_output_array, NULL)

/* Tensor #205 */
AI_TENSOR_OBJ_DECLARE(
  transpose_64_output, AI_STATIC,
  205, 0x1,
  AI_SHAPE_INIT(4, 1, 5, 32, 2), AI_STRIDE_INIT(4, 1, 1, 5, 160),
  1, &transpose_64_output_array, &transpose_64_output_array_intq)

/* Tensor #206 */
AI_TENSOR_OBJ_DECLARE(
  transpose_72_0_1_gemm_73_conversion_output, AI_STATIC,
  206, 0x0,
  AI_SHAPE_INIT(4, 1, 32, 5, 2), AI_STRIDE_INIT(4, 4, 4, 128, 640),
  1, &transpose_72_0_1_gemm_73_conversion_output_array, NULL)

/* Tensor #207 */
AI_TENSOR_OBJ_DECLARE(
  transpose_72_output, AI_STATIC,
  207, 0x1,
  AI_SHAPE_INIT(4, 1, 32, 5, 2), AI_STRIDE_INIT(4, 1, 1, 32, 160),
  1, &transpose_72_output_array, &transpose_72_output_array_intq)

/* Tensor #208 */
AI_TENSOR_OBJ_DECLARE(
  transpose_75_output, AI_STATIC,
  208, 0x1,
  AI_SHAPE_INIT(4, 1, 32, 2, 5), AI_STRIDE_INIT(4, 1, 1, 32, 64),
  1, &transpose_75_output_array, &transpose_75_output_array_intq)

/* Tensor #209 */
AI_TENSOR_OBJ_DECLARE(
  transpose_75_output0, AI_STATIC,
  209, 0x1,
  AI_SHAPE_INIT(4, 1, 64, 1, 5), AI_STRIDE_INIT(4, 1, 1, 64, 64),
  1, &transpose_75_output_array, &transpose_75_output_array_intq)

/* Tensor #210 */
AI_TENSOR_OBJ_DECLARE(
  where_4_output, AI_STATIC,
  210, 0x0,
  AI_SHAPE_INIT(4, 1, 5, 1, 1), AI_STRIDE_INIT(4, 4, 4, 20, 20),
  1, &where_4_output_array, NULL)



/**  Layer declarations section  **********************************************/



AI_STATIC_CONST ai_i32 nl_110_nl_params_data[] = { 1246771200, 22, -496 };
AI_ARRAY_OBJ_DECLARE(
    nl_110_nl_params, AI_ARRAY_FORMAT_S32,
    nl_110_nl_params_data, nl_110_nl_params_data, 3, AI_STATIC_CONST)
AI_TENSOR_CHAIN_OBJ_DECLARE(
  nl_110_chain, AI_STATIC_CONST, 4,
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &gemm_109_output),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &nl_110_output),
  AI_TENSOR_LIST_OBJ_EMPTY,
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &nl_110_scratch0)
)

AI_LAYER_OBJ_DECLARE(
  nl_110_layer, 110,
  SM_TYPE, 0x0, NULL,
  sm, forward_sm_integer,
  &nl_110_chain,
  NULL, &nl_110_layer, AI_STATIC, 
  .nl_params = &nl_110_nl_params, 
  .axis = AI_SHAPE_CHANNEL, 
)

AI_TENSOR_CHAIN_OBJ_DECLARE(
  gemm_109_chain, AI_STATIC_CONST, 4,
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &slice_108_gather_0_output),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &gemm_109_output),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 2, &gemm_109_weights, &gemm_109_bias),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &gemm_109_scratch0)
)

AI_LAYER_OBJ_DECLARE(
  gemm_109_layer, 109,
  DENSE_TYPE, 0x0, NULL,
  dense, forward_dense_integer_SSSA_ch,
  &gemm_109_chain,
  NULL, &nl_110_layer, AI_STATIC, 
)

AI_TENSOR_CHAIN_OBJ_DECLARE(
  slice_108_gather_0_chain, AI_STATIC_CONST, 4,
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 2, &eltwise_107_output, &slice_108_gather_0_placeholder),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &slice_108_gather_0_output),
  AI_TENSOR_LIST_OBJ_EMPTY,
  AI_TENSOR_LIST_OBJ_EMPTY
)

AI_LAYER_OBJ_DECLARE(
  slice_108_gather_0_layer, 108,
  GATHER_TYPE, 0x0, NULL,
  gather, forward_gather,
  &slice_108_gather_0_chain,
  NULL, &gemm_109_layer, AI_STATIC, 
  .axis = AI_SHAPE_HEIGHT, 
)

AI_TENSOR_CHAIN_OBJ_DECLARE(
  eltwise_107_chain, AI_STATIC_CONST, 4,
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 2, &eltwise_106_output, &eltwise_105_output),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &eltwise_107_output),
  AI_TENSOR_LIST_OBJ_EMPTY,
  AI_TENSOR_LIST_OBJ_EMPTY
)

AI_LAYER_OBJ_DECLARE(
  eltwise_107_layer, 107,
  ELTWISE_INTEGER_TYPE, 0x0, NULL,
  eltwise_integer, forward_eltwise_integer_INT8,
  &eltwise_107_chain,
  NULL, &slice_108_gather_0_layer, AI_STATIC, 
  .operation = ai_sum_f32, 
  .buffer_operation = ai_sum_buffer_INT8, 
)

AI_TENSOR_CHAIN_OBJ_DECLARE(
  eltwise_105_chain, AI_STATIC_CONST, 4,
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 2, &eltwise_104_output, &tfl_pseudo_qconst2),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &eltwise_105_output),
  AI_TENSOR_LIST_OBJ_EMPTY,
  AI_TENSOR_LIST_OBJ_EMPTY
)

AI_LAYER_OBJ_DECLARE(
  eltwise_105_layer, 105,
  ELTWISE_INTEGER_TYPE, 0x0, NULL,
  eltwise_integer, forward_eltwise_integer_INT8,
  &eltwise_105_chain,
  NULL, &eltwise_107_layer, AI_STATIC, 
  .operation = ai_sum_f32, 
  .buffer_operation = ai_sum_buffer_INT8, 
)

AI_TENSOR_CHAIN_OBJ_DECLARE(
  eltwise_104_chain, AI_STATIC_CONST, 4,
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 2, &conversion_98_output, &eltwise_103_output),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &eltwise_104_output),
  AI_TENSOR_LIST_OBJ_EMPTY,
  AI_TENSOR_LIST_OBJ_EMPTY
)

AI_LAYER_OBJ_DECLARE(
  eltwise_104_layer, 104,
  ELTWISE_INTEGER_TYPE, 0x0, NULL,
  eltwise_integer, forward_eltwise_integer_INT8,
  &eltwise_104_chain,
  NULL, &eltwise_105_layer, AI_STATIC, 
  .operation = ai_mul_f32, 
  .buffer_operation = ai_mul_buffer_INT8, 
)

AI_TENSOR_CHAIN_OBJ_DECLARE(
  conversion_98_chain, AI_STATIC_CONST, 4,
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &nl_97_output),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &conversion_98_output),
  AI_TENSOR_LIST_OBJ_EMPTY,
  AI_TENSOR_LIST_OBJ_EMPTY
)

AI_LAYER_OBJ_DECLARE(
  conversion_98_layer, 98,
  NL_TYPE, 0x0, NULL,
  nl, node_convert,
  &conversion_98_chain,
  NULL, &eltwise_104_layer, AI_STATIC, 
)

AI_TENSOR_CHAIN_OBJ_DECLARE(
  nl_97_chain, AI_STATIC_CONST, 4,
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &conversion_96_output),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &nl_97_output),
  AI_TENSOR_LIST_OBJ_EMPTY,
  AI_TENSOR_LIST_OBJ_EMPTY
)

AI_LAYER_OBJ_DECLARE(
  nl_97_layer, 97,
  NL_TYPE, 0x0, NULL,
  nl, forward_neg,
  &nl_97_chain,
  NULL, &conversion_98_layer, AI_STATIC, 
  .nl_params = NULL, 
)

AI_TENSOR_CHAIN_OBJ_DECLARE(
  conversion_96_chain, AI_STATIC_CONST, 4,
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &reduce_95_Mul_0_0_conversion_96_conversion_output),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &conversion_96_output),
  AI_TENSOR_LIST_OBJ_EMPTY,
  AI_TENSOR_LIST_OBJ_EMPTY
)

AI_LAYER_OBJ_DECLARE(
  conversion_96_layer, 96,
  NL_TYPE, 0x0, NULL,
  nl, node_convert,
  &conversion_96_chain,
  NULL, &nl_97_layer, AI_STATIC, 
)

AI_TENSOR_CHAIN_OBJ_DECLARE(
  eltwise_106_chain, AI_STATIC_CONST, 4,
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 2, &eltwise_94_output, &eltwise_103_output),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &eltwise_106_output),
  AI_TENSOR_LIST_OBJ_EMPTY,
  AI_TENSOR_LIST_OBJ_EMPTY
)

AI_LAYER_OBJ_DECLARE(
  eltwise_106_layer, 106,
  ELTWISE_INTEGER_TYPE, 0x0, NULL,
  eltwise_integer, forward_eltwise_integer_INT8,
  &eltwise_106_chain,
  NULL, &conversion_96_layer, AI_STATIC, 
  .operation = ai_mul_f32, 
  .buffer_operation = ai_mul_buffer_INT8, 
)

AI_TENSOR_CHAIN_OBJ_DECLARE(
  eltwise_103_chain, AI_STATIC_CONST, 4,
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 2, &nl_102_output, &tfl_pseudo_qconst3),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &eltwise_103_output),
  AI_TENSOR_LIST_OBJ_EMPTY,
  AI_TENSOR_LIST_OBJ_EMPTY
)

AI_LAYER_OBJ_DECLARE(
  eltwise_103_layer, 103,
  ELTWISE_INTEGER_TYPE, 0x0, NULL,
  eltwise_integer, forward_eltwise_integer_INT8,
  &eltwise_103_chain,
  NULL, &eltwise_106_layer, AI_STATIC, 
  .operation = ai_mul_f32, 
  .buffer_operation = ai_mul_buffer_INT8, 
)


AI_STATIC_CONST ai_i8 nl_102_nl_params_data[] = { -128, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 126, 124, 121, 119, 117, 114, 112, 110, 108, 106, 104, 102, 100, 98, 96, 95, 93, 91, 90, 88, 86, 85, 83, 82, 80, 79, 78, 76, 75, 74, 72, 71, 70, 69, 68, 66, 65, 64, 63, 62, 61, 60, 59, 58, 57, 56, 55, 54, 53, 52, 51, 50, 49, 48, 48, 47, 46, 45, 44, 43, 43, 42, 41, 40, 40, 39, 38, 37, 37, 36, 35, 35, 34, 33, 33, 32, 31, 31, 30, 29, 29, 28, 28, 27, 26, 26, 25, 25, 24, 24, 23, 23, 22, 21, 21, 20, 20, 19, 19, 18, 18, 17, 17, 16, 16, 16, 15, 15, 14, 14, 13, 13, 12, 12, 12, 11, 11, 10, 10, 9, 9, 9, 8, 8, 7, 7, 7, 6, 6, 6, 5, 5, 4, 4, 4, 3, 3, 3, 2, 2, 2, 1, 1, 1, 0, 0, 0, -1, -1, -1, -2, -2, -2, -3, -3, -3, -4, -4, -4, -4, -5, -5, -5, -6, -6, -6, -7, -7, -7, -7, -8, -8, -8, -8, -9, -9, -9, -10, -10, -10, -10, -11, -11, -11, -11, -12, -12, -12, -12, -13, -13, -13, -13, -13, -14, -14, -14, -14, -15, -15, -15, -15, -16, -16, -16, -16, -16 };
AI_ARRAY_OBJ_DECLARE(
    nl_102_nl_params, AI_ARRAY_FORMAT_S8,
    nl_102_nl_params_data, nl_102_nl_params_data, 256, AI_STATIC_CONST)
AI_TENSOR_CHAIN_OBJ_DECLARE(
  nl_102_chain, AI_STATIC_CONST, 4,
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &eltwise_101_output),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &nl_102_output),
  AI_TENSOR_LIST_OBJ_EMPTY,
  AI_TENSOR_LIST_OBJ_EMPTY
)

AI_LAYER_OBJ_DECLARE(
  nl_102_layer, 102,
  NL_TYPE, 0x0, NULL,
  nl, forward_nl_integer,
  &nl_102_chain,
  NULL, &eltwise_103_layer, AI_STATIC, 
  .nl_params = &nl_102_nl_params, 
)

AI_TENSOR_CHAIN_OBJ_DECLARE(
  eltwise_101_chain, AI_STATIC_CONST, 4,
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 2, &reduce_100_Mul_0_0_eltwise_101_conversion_output, &tfl_pseudo_qconst26),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &eltwise_101_output),
  AI_TENSOR_LIST_OBJ_EMPTY,
  AI_TENSOR_LIST_OBJ_EMPTY
)

AI_LAYER_OBJ_DECLARE(
  eltwise_101_layer, 101,
  ELTWISE_INTEGER_TYPE, 0x0, NULL,
  eltwise_integer, forward_eltwise_integer_INT8,
  &eltwise_101_chain,
  NULL, &nl_102_layer, AI_STATIC, 
  .operation = ai_sum_f32, 
  .buffer_operation = ai_sum_buffer_INT8, 
)

AI_TENSOR_CHAIN_OBJ_DECLARE(
  reduce_100_Mul_0_0_eltwise_101_conversion_chain, AI_STATIC_CONST, 4,
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &reduce_100_Mul_output),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &reduce_100_Mul_0_0_eltwise_101_conversion_output),
  AI_TENSOR_LIST_OBJ_EMPTY,
  AI_TENSOR_LIST_OBJ_EMPTY
)

AI_LAYER_OBJ_DECLARE(
  reduce_100_Mul_0_0_eltwise_101_conversion_layer, 100,
  NL_TYPE, 0x0, NULL,
  nl, node_convert,
  &reduce_100_Mul_0_0_eltwise_101_conversion_chain,
  NULL, &eltwise_101_layer, AI_STATIC, 
)

AI_TENSOR_CHAIN_OBJ_DECLARE(
  reduce_100_Mul_chain, AI_STATIC_CONST, 4,
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &reduce_100_output),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &reduce_100_Mul_output),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 2, &reduce_28_Mul_scale, &reduce_28_Mul_bias),
  AI_TENSOR_LIST_OBJ_EMPTY
)

AI_LAYER_OBJ_DECLARE(
  reduce_100_Mul_layer, 100,
  BN_TYPE, 0x0, NULL,
  bn, forward_bn,
  &reduce_100_Mul_chain,
  NULL, &reduce_100_Mul_0_0_eltwise_101_conversion_layer, AI_STATIC, 
)


AI_STATIC_CONST ai_float reduce_100_neutral_value_data[] = { 0.0f };
AI_ARRAY_OBJ_DECLARE(
    reduce_100_neutral_value, AI_ARRAY_FORMAT_FLOAT,
    reduce_100_neutral_value_data, reduce_100_neutral_value_data, 1, AI_STATIC_CONST)
AI_TENSOR_CHAIN_OBJ_DECLARE(
  reduce_100_chain, AI_STATIC_CONST, 4,
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &eltwise_99_output),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &reduce_100_output),
  AI_TENSOR_LIST_OBJ_EMPTY,
  AI_TENSOR_LIST_OBJ_EMPTY
)

AI_LAYER_OBJ_DECLARE(
  reduce_100_layer, 100,
  REDUCE_TYPE, 0x0, NULL,
  reduce, forward_reduce,
  &reduce_100_chain,
  NULL, &reduce_100_Mul_layer, AI_STATIC, 
  .operation = ai_sum, 
  .neutral_value = &reduce_100_neutral_value, 
)

AI_TENSOR_CHAIN_OBJ_DECLARE(
  eltwise_99_chain, AI_STATIC_CONST, 4,
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 2, &eltwise_94_0_0_reduce_95_conversion_output, &reduce_95_Mul_0_0_conversion_96_conversion_0_1_eltwise_99_conversion_output),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &eltwise_99_output),
  AI_TENSOR_LIST_OBJ_EMPTY,
  AI_TENSOR_LIST_OBJ_EMPTY
)

AI_LAYER_OBJ_DECLARE(
  eltwise_99_layer, 99,
  ELTWISE_TYPE, 0x0, NULL,
  eltwise, forward_eltwise,
  &eltwise_99_chain,
  NULL, &reduce_100_layer, AI_STATIC, 
  .operation = ai_squared_diff, 
  .buffer_operation = ai_squared_diff_buffer, 
)

AI_TENSOR_CHAIN_OBJ_DECLARE(
  reduce_95_Mul_0_0_conversion_96_conversion_0_1_eltwise_99_conversion_chain, AI_STATIC_CONST, 4,
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &reduce_95_Mul_0_0_conversion_96_conversion_output),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &reduce_95_Mul_0_0_conversion_96_conversion_0_1_eltwise_99_conversion_output),
  AI_TENSOR_LIST_OBJ_EMPTY,
  AI_TENSOR_LIST_OBJ_EMPTY
)

AI_LAYER_OBJ_DECLARE(
  reduce_95_Mul_0_0_conversion_96_conversion_0_1_eltwise_99_conversion_layer, 95,
  NL_TYPE, 0x0, NULL,
  nl, node_convert,
  &reduce_95_Mul_0_0_conversion_96_conversion_0_1_eltwise_99_conversion_chain,
  NULL, &eltwise_99_layer, AI_STATIC, 
)

AI_TENSOR_CHAIN_OBJ_DECLARE(
  reduce_95_Mul_0_0_conversion_96_conversion_chain, AI_STATIC_CONST, 4,
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &reduce_95_Mul_output),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &reduce_95_Mul_0_0_conversion_96_conversion_output),
  AI_TENSOR_LIST_OBJ_EMPTY,
  AI_TENSOR_LIST_OBJ_EMPTY
)

AI_LAYER_OBJ_DECLARE(
  reduce_95_Mul_0_0_conversion_96_conversion_layer, 95,
  NL_TYPE, 0x0, NULL,
  nl, node_convert,
  &reduce_95_Mul_0_0_conversion_96_conversion_chain,
  NULL, &reduce_95_Mul_0_0_conversion_96_conversion_0_1_eltwise_99_conversion_layer, AI_STATIC, 
)

AI_TENSOR_CHAIN_OBJ_DECLARE(
  reduce_95_Mul_chain, AI_STATIC_CONST, 4,
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &reduce_95_output),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &reduce_95_Mul_output),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 2, &reduce_28_Mul_scale, &reduce_28_Mul_bias),
  AI_TENSOR_LIST_OBJ_EMPTY
)

AI_LAYER_OBJ_DECLARE(
  reduce_95_Mul_layer, 95,
  BN_TYPE, 0x0, NULL,
  bn, forward_bn,
  &reduce_95_Mul_chain,
  NULL, &reduce_95_Mul_0_0_conversion_96_conversion_layer, AI_STATIC, 
)


AI_STATIC_CONST ai_float reduce_95_neutral_value_data[] = { 0.0f };
AI_ARRAY_OBJ_DECLARE(
    reduce_95_neutral_value, AI_ARRAY_FORMAT_FLOAT,
    reduce_95_neutral_value_data, reduce_95_neutral_value_data, 1, AI_STATIC_CONST)
AI_TENSOR_CHAIN_OBJ_DECLARE(
  reduce_95_chain, AI_STATIC_CONST, 4,
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &eltwise_94_0_0_reduce_95_conversion_output),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &reduce_95_output),
  AI_TENSOR_LIST_OBJ_EMPTY,
  AI_TENSOR_LIST_OBJ_EMPTY
)

AI_LAYER_OBJ_DECLARE(
  reduce_95_layer, 95,
  REDUCE_TYPE, 0x0, NULL,
  reduce, forward_reduce,
  &reduce_95_chain,
  NULL, &reduce_95_Mul_layer, AI_STATIC, 
  .operation = ai_sum, 
  .neutral_value = &reduce_95_neutral_value, 
)

AI_TENSOR_CHAIN_OBJ_DECLARE(
  eltwise_94_0_0_reduce_95_conversion_chain, AI_STATIC_CONST, 4,
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &eltwise_94_output),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &eltwise_94_0_0_reduce_95_conversion_output),
  AI_TENSOR_LIST_OBJ_EMPTY,
  AI_TENSOR_LIST_OBJ_EMPTY
)

AI_LAYER_OBJ_DECLARE(
  eltwise_94_0_0_reduce_95_conversion_layer, 94,
  NL_TYPE, 0x0, NULL,
  nl, node_convert,
  &eltwise_94_0_0_reduce_95_conversion_chain,
  NULL, &reduce_95_layer, AI_STATIC, 
)

AI_TENSOR_CHAIN_OBJ_DECLARE(
  eltwise_94_chain, AI_STATIC_CONST, 4,
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 2, &eltwise_91_output, &gemm_93_output),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &eltwise_94_output),
  AI_TENSOR_LIST_OBJ_EMPTY,
  AI_TENSOR_LIST_OBJ_EMPTY
)

AI_LAYER_OBJ_DECLARE(
  eltwise_94_layer, 94,
  ELTWISE_INTEGER_TYPE, 0x0, NULL,
  eltwise_integer, forward_eltwise_integer_INT8,
  &eltwise_94_chain,
  NULL, &eltwise_94_0_0_reduce_95_conversion_layer, AI_STATIC, 
  .operation = ai_sum_f32, 
  .buffer_operation = ai_sum_buffer_INT8, 
)

AI_TENSOR_CHAIN_OBJ_DECLARE(
  gemm_93_chain, AI_STATIC_CONST, 4,
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &gemm_92_output),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &gemm_93_output),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 3, &gemm_93_weights, &gemm_93_bias, NULL),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &gemm_93_scratch0)
)

AI_LAYER_OBJ_DECLARE(
  gemm_93_layer, 93,
  CONV2D_TYPE, 0x0, NULL,
  conv2d, forward_pw_sssa8_ch,
  &gemm_93_chain,
  NULL, &eltwise_94_layer, AI_STATIC, 
  .groups = 1, 
  .filter_stride = AI_SHAPE_2D_INIT(1, 1), 
  .dilation = AI_SHAPE_2D_INIT(1, 1), 
  .filter_pad = AI_SHAPE_INIT(4, 0, 0, 0, 0), 
  .in_ch_format = AI_LAYER_FORMAT_CHANNEL_LAST_VALID, 
  .out_ch_format = AI_LAYER_FORMAT_CHANNEL_LAST_VALID, 
)

AI_TENSOR_CHAIN_OBJ_DECLARE(
  gemm_92_chain, AI_STATIC_CONST, 4,
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &eltwise_91_output),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &gemm_92_output),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 3, &gemm_92_weights, &gemm_92_bias, NULL),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &gemm_92_scratch0)
)

AI_LAYER_OBJ_DECLARE(
  gemm_92_layer, 92,
  CONV2D_TYPE, 0x0, NULL,
  conv2d, forward_pw_sssa8_ch,
  &gemm_92_chain,
  NULL, &gemm_93_layer, AI_STATIC, 
  .groups = 1, 
  .filter_stride = AI_SHAPE_2D_INIT(1, 1), 
  .dilation = AI_SHAPE_2D_INIT(1, 1), 
  .filter_pad = AI_SHAPE_INIT(4, 0, 0, 0, 0), 
  .in_ch_format = AI_LAYER_FORMAT_CHANNEL_LAST_VALID, 
  .out_ch_format = AI_LAYER_FORMAT_CHANNEL_LAST_VALID, 
)

AI_TENSOR_CHAIN_OBJ_DECLARE(
  eltwise_91_chain, AI_STATIC_CONST, 4,
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 2, &eltwise_90_output, &eltwise_89_output),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &eltwise_91_output),
  AI_TENSOR_LIST_OBJ_EMPTY,
  AI_TENSOR_LIST_OBJ_EMPTY
)

AI_LAYER_OBJ_DECLARE(
  eltwise_91_layer, 91,
  ELTWISE_INTEGER_TYPE, 0x0, NULL,
  eltwise_integer, forward_eltwise_integer_INT8,
  &eltwise_91_chain,
  NULL, &gemm_92_layer, AI_STATIC, 
  .operation = ai_sum_f32, 
  .buffer_operation = ai_sum_buffer_INT8, 
)

AI_TENSOR_CHAIN_OBJ_DECLARE(
  eltwise_89_chain, AI_STATIC_CONST, 4,
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 2, &eltwise_88_output, &tfl_pseudo_qconst8),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &eltwise_89_output),
  AI_TENSOR_LIST_OBJ_EMPTY,
  AI_TENSOR_LIST_OBJ_EMPTY
)

AI_LAYER_OBJ_DECLARE(
  eltwise_89_layer, 89,
  ELTWISE_INTEGER_TYPE, 0x0, NULL,
  eltwise_integer, forward_eltwise_integer_INT8,
  &eltwise_89_chain,
  NULL, &eltwise_91_layer, AI_STATIC, 
  .operation = ai_sum_f32, 
  .buffer_operation = ai_sum_buffer_INT8, 
)

AI_TENSOR_CHAIN_OBJ_DECLARE(
  eltwise_88_chain, AI_STATIC_CONST, 4,
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 2, &conversion_82_output, &eltwise_87_output),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &eltwise_88_output),
  AI_TENSOR_LIST_OBJ_EMPTY,
  AI_TENSOR_LIST_OBJ_EMPTY
)

AI_LAYER_OBJ_DECLARE(
  eltwise_88_layer, 88,
  ELTWISE_INTEGER_TYPE, 0x0, NULL,
  eltwise_integer, forward_eltwise_integer_INT8,
  &eltwise_88_chain,
  NULL, &eltwise_89_layer, AI_STATIC, 
  .operation = ai_mul_f32, 
  .buffer_operation = ai_mul_buffer_INT8, 
)

AI_TENSOR_CHAIN_OBJ_DECLARE(
  conversion_82_chain, AI_STATIC_CONST, 4,
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &nl_81_output),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &conversion_82_output),
  AI_TENSOR_LIST_OBJ_EMPTY,
  AI_TENSOR_LIST_OBJ_EMPTY
)

AI_LAYER_OBJ_DECLARE(
  conversion_82_layer, 82,
  NL_TYPE, 0x0, NULL,
  nl, node_convert,
  &conversion_82_chain,
  NULL, &eltwise_88_layer, AI_STATIC, 
)

AI_TENSOR_CHAIN_OBJ_DECLARE(
  nl_81_chain, AI_STATIC_CONST, 4,
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &conversion_80_output),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &nl_81_output),
  AI_TENSOR_LIST_OBJ_EMPTY,
  AI_TENSOR_LIST_OBJ_EMPTY
)

AI_LAYER_OBJ_DECLARE(
  nl_81_layer, 81,
  NL_TYPE, 0x0, NULL,
  nl, forward_neg,
  &nl_81_chain,
  NULL, &conversion_82_layer, AI_STATIC, 
  .nl_params = NULL, 
)

AI_TENSOR_CHAIN_OBJ_DECLARE(
  conversion_80_chain, AI_STATIC_CONST, 4,
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &reduce_79_Mul_0_0_conversion_80_conversion_output),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &conversion_80_output),
  AI_TENSOR_LIST_OBJ_EMPTY,
  AI_TENSOR_LIST_OBJ_EMPTY
)

AI_LAYER_OBJ_DECLARE(
  conversion_80_layer, 80,
  NL_TYPE, 0x0, NULL,
  nl, node_convert,
  &conversion_80_chain,
  NULL, &nl_81_layer, AI_STATIC, 
)

AI_TENSOR_CHAIN_OBJ_DECLARE(
  eltwise_90_chain, AI_STATIC_CONST, 4,
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 2, &eltwise_78_output, &eltwise_87_output),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &eltwise_90_output),
  AI_TENSOR_LIST_OBJ_EMPTY,
  AI_TENSOR_LIST_OBJ_EMPTY
)

AI_LAYER_OBJ_DECLARE(
  eltwise_90_layer, 90,
  ELTWISE_INTEGER_TYPE, 0x0, NULL,
  eltwise_integer, forward_eltwise_integer_INT8,
  &eltwise_90_chain,
  NULL, &conversion_80_layer, AI_STATIC, 
  .operation = ai_mul_f32, 
  .buffer_operation = ai_mul_buffer_INT8, 
)

AI_TENSOR_CHAIN_OBJ_DECLARE(
  eltwise_87_chain, AI_STATIC_CONST, 4,
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 2, &nl_86_output, &tfl_pseudo_qconst9),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &eltwise_87_output),
  AI_TENSOR_LIST_OBJ_EMPTY,
  AI_TENSOR_LIST_OBJ_EMPTY
)

AI_LAYER_OBJ_DECLARE(
  eltwise_87_layer, 87,
  ELTWISE_INTEGER_TYPE, 0x0, NULL,
  eltwise_integer, forward_eltwise_integer_INT8,
  &eltwise_87_chain,
  NULL, &eltwise_90_layer, AI_STATIC, 
  .operation = ai_mul_f32, 
  .buffer_operation = ai_mul_buffer_INT8, 
)


AI_STATIC_CONST ai_i8 nl_86_nl_params_data[] = { -128, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 126, 125, 125, 124, 123, 122, 121, 121, 120, 119, 118, 118, 117, 116, 115, 115, 114, 113, 113, 112, 111, 110, 110, 109, 108, 108, 107, 106, 106, 105, 105, 104, 103, 103, 102, 101, 101, 100, 100, 99, 98, 98, 97, 97, 96, 96, 95, 94, 94, 93, 93, 92, 92, 91, 91, 90, 90, 89, 89, 88, 88, 87, 87, 86, 86, 85, 85, 84, 84, 83, 83, 82, 82, 81, 81, 80, 80, 80, 79, 79, 78, 78, 77, 77, 76, 76, 76, 75, 75, 74, 74, 74, 73, 73, 72, 72, 71, 71, 71, 70, 70, 70 };
AI_ARRAY_OBJ_DECLARE(
    nl_86_nl_params, AI_ARRAY_FORMAT_S8,
    nl_86_nl_params_data, nl_86_nl_params_data, 256, AI_STATIC_CONST)
AI_TENSOR_CHAIN_OBJ_DECLARE(
  nl_86_chain, AI_STATIC_CONST, 4,
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &eltwise_85_output),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &nl_86_output),
  AI_TENSOR_LIST_OBJ_EMPTY,
  AI_TENSOR_LIST_OBJ_EMPTY
)

AI_LAYER_OBJ_DECLARE(
  nl_86_layer, 86,
  NL_TYPE, 0x0, NULL,
  nl, forward_nl_integer,
  &nl_86_chain,
  NULL, &eltwise_87_layer, AI_STATIC, 
  .nl_params = &nl_86_nl_params, 
)

AI_TENSOR_CHAIN_OBJ_DECLARE(
  eltwise_85_chain, AI_STATIC_CONST, 4,
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 2, &reduce_84_Mul_0_0_eltwise_85_conversion_output, &tfl_pseudo_qconst26),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &eltwise_85_output),
  AI_TENSOR_LIST_OBJ_EMPTY,
  AI_TENSOR_LIST_OBJ_EMPTY
)

AI_LAYER_OBJ_DECLARE(
  eltwise_85_layer, 85,
  ELTWISE_INTEGER_TYPE, 0x0, NULL,
  eltwise_integer, forward_eltwise_integer_INT8,
  &eltwise_85_chain,
  NULL, &nl_86_layer, AI_STATIC, 
  .operation = ai_sum_f32, 
  .buffer_operation = ai_sum_buffer_INT8, 
)

AI_TENSOR_CHAIN_OBJ_DECLARE(
  reduce_84_Mul_0_0_eltwise_85_conversion_chain, AI_STATIC_CONST, 4,
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &reduce_84_Mul_output),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &reduce_84_Mul_0_0_eltwise_85_conversion_output),
  AI_TENSOR_LIST_OBJ_EMPTY,
  AI_TENSOR_LIST_OBJ_EMPTY
)

AI_LAYER_OBJ_DECLARE(
  reduce_84_Mul_0_0_eltwise_85_conversion_layer, 84,
  NL_TYPE, 0x0, NULL,
  nl, node_convert,
  &reduce_84_Mul_0_0_eltwise_85_conversion_chain,
  NULL, &eltwise_85_layer, AI_STATIC, 
)

AI_TENSOR_CHAIN_OBJ_DECLARE(
  reduce_84_Mul_chain, AI_STATIC_CONST, 4,
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &reduce_84_output),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &reduce_84_Mul_output),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 2, &reduce_28_Mul_scale, &reduce_28_Mul_bias),
  AI_TENSOR_LIST_OBJ_EMPTY
)

AI_LAYER_OBJ_DECLARE(
  reduce_84_Mul_layer, 84,
  BN_TYPE, 0x0, NULL,
  bn, forward_bn,
  &reduce_84_Mul_chain,
  NULL, &reduce_84_Mul_0_0_eltwise_85_conversion_layer, AI_STATIC, 
)


AI_STATIC_CONST ai_float reduce_84_neutral_value_data[] = { 0.0f };
AI_ARRAY_OBJ_DECLARE(
    reduce_84_neutral_value, AI_ARRAY_FORMAT_FLOAT,
    reduce_84_neutral_value_data, reduce_84_neutral_value_data, 1, AI_STATIC_CONST)
AI_TENSOR_CHAIN_OBJ_DECLARE(
  reduce_84_chain, AI_STATIC_CONST, 4,
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &eltwise_83_output),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &reduce_84_output),
  AI_TENSOR_LIST_OBJ_EMPTY,
  AI_TENSOR_LIST_OBJ_EMPTY
)

AI_LAYER_OBJ_DECLARE(
  reduce_84_layer, 84,
  REDUCE_TYPE, 0x0, NULL,
  reduce, forward_reduce,
  &reduce_84_chain,
  NULL, &reduce_84_Mul_layer, AI_STATIC, 
  .operation = ai_sum, 
  .neutral_value = &reduce_84_neutral_value, 
)

AI_TENSOR_CHAIN_OBJ_DECLARE(
  eltwise_83_chain, AI_STATIC_CONST, 4,
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 2, &eltwise_78_0_0_reduce_79_conversion_output, &reduce_79_Mul_0_0_conversion_80_conversion_0_1_eltwise_83_conversion_output),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &eltwise_83_output),
  AI_TENSOR_LIST_OBJ_EMPTY,
  AI_TENSOR_LIST_OBJ_EMPTY
)

AI_LAYER_OBJ_DECLARE(
  eltwise_83_layer, 83,
  ELTWISE_TYPE, 0x0, NULL,
  eltwise, forward_eltwise,
  &eltwise_83_chain,
  NULL, &reduce_84_layer, AI_STATIC, 
  .operation = ai_squared_diff, 
  .buffer_operation = ai_squared_diff_buffer, 
)

AI_TENSOR_CHAIN_OBJ_DECLARE(
  reduce_79_Mul_0_0_conversion_80_conversion_0_1_eltwise_83_conversion_chain, AI_STATIC_CONST, 4,
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &reduce_79_Mul_0_0_conversion_80_conversion_output),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &reduce_79_Mul_0_0_conversion_80_conversion_0_1_eltwise_83_conversion_output),
  AI_TENSOR_LIST_OBJ_EMPTY,
  AI_TENSOR_LIST_OBJ_EMPTY
)

AI_LAYER_OBJ_DECLARE(
  reduce_79_Mul_0_0_conversion_80_conversion_0_1_eltwise_83_conversion_layer, 79,
  NL_TYPE, 0x0, NULL,
  nl, node_convert,
  &reduce_79_Mul_0_0_conversion_80_conversion_0_1_eltwise_83_conversion_chain,
  NULL, &eltwise_83_layer, AI_STATIC, 
)

AI_TENSOR_CHAIN_OBJ_DECLARE(
  reduce_79_Mul_0_0_conversion_80_conversion_chain, AI_STATIC_CONST, 4,
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &reduce_79_Mul_output),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &reduce_79_Mul_0_0_conversion_80_conversion_output),
  AI_TENSOR_LIST_OBJ_EMPTY,
  AI_TENSOR_LIST_OBJ_EMPTY
)

AI_LAYER_OBJ_DECLARE(
  reduce_79_Mul_0_0_conversion_80_conversion_layer, 79,
  NL_TYPE, 0x0, NULL,
  nl, node_convert,
  &reduce_79_Mul_0_0_conversion_80_conversion_chain,
  NULL, &reduce_79_Mul_0_0_conversion_80_conversion_0_1_eltwise_83_conversion_layer, AI_STATIC, 
)

AI_TENSOR_CHAIN_OBJ_DECLARE(
  reduce_79_Mul_chain, AI_STATIC_CONST, 4,
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &reduce_79_output),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &reduce_79_Mul_output),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 2, &reduce_28_Mul_scale, &reduce_28_Mul_bias),
  AI_TENSOR_LIST_OBJ_EMPTY
)

AI_LAYER_OBJ_DECLARE(
  reduce_79_Mul_layer, 79,
  BN_TYPE, 0x0, NULL,
  bn, forward_bn,
  &reduce_79_Mul_chain,
  NULL, &reduce_79_Mul_0_0_conversion_80_conversion_layer, AI_STATIC, 
)


AI_STATIC_CONST ai_float reduce_79_neutral_value_data[] = { 0.0f };
AI_ARRAY_OBJ_DECLARE(
    reduce_79_neutral_value, AI_ARRAY_FORMAT_FLOAT,
    reduce_79_neutral_value_data, reduce_79_neutral_value_data, 1, AI_STATIC_CONST)
AI_TENSOR_CHAIN_OBJ_DECLARE(
  reduce_79_chain, AI_STATIC_CONST, 4,
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &eltwise_78_0_0_reduce_79_conversion_output),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &reduce_79_output),
  AI_TENSOR_LIST_OBJ_EMPTY,
  AI_TENSOR_LIST_OBJ_EMPTY
)

AI_LAYER_OBJ_DECLARE(
  reduce_79_layer, 79,
  REDUCE_TYPE, 0x0, NULL,
  reduce, forward_reduce,
  &reduce_79_chain,
  NULL, &reduce_79_Mul_layer, AI_STATIC, 
  .operation = ai_sum, 
  .neutral_value = &reduce_79_neutral_value, 
)

AI_TENSOR_CHAIN_OBJ_DECLARE(
  eltwise_78_0_0_reduce_79_conversion_chain, AI_STATIC_CONST, 4,
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &eltwise_78_output),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &eltwise_78_0_0_reduce_79_conversion_output),
  AI_TENSOR_LIST_OBJ_EMPTY,
  AI_TENSOR_LIST_OBJ_EMPTY
)

AI_LAYER_OBJ_DECLARE(
  eltwise_78_0_0_reduce_79_conversion_layer, 78,
  NL_TYPE, 0x0, NULL,
  nl, node_convert,
  &eltwise_78_0_0_reduce_79_conversion_chain,
  NULL, &reduce_79_layer, AI_STATIC, 
)

AI_TENSOR_CHAIN_OBJ_DECLARE(
  eltwise_78_chain, AI_STATIC_CONST, 4,
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 2, &eltwise_56_output, &gemm_77_output),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &eltwise_78_output),
  AI_TENSOR_LIST_OBJ_EMPTY,
  AI_TENSOR_LIST_OBJ_EMPTY
)

AI_LAYER_OBJ_DECLARE(
  eltwise_78_layer, 78,
  ELTWISE_INTEGER_TYPE, 0x0, NULL,
  eltwise_integer, forward_eltwise_integer_INT8,
  &eltwise_78_chain,
  NULL, &eltwise_78_0_0_reduce_79_conversion_layer, AI_STATIC, 
  .operation = ai_sum_f32, 
  .buffer_operation = ai_sum_buffer_INT8, 
)

AI_TENSOR_CHAIN_OBJ_DECLARE(
  gemm_77_chain, AI_STATIC_CONST, 4,
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &transpose_75_output0),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &gemm_77_output),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 3, &gemm_77_weights, &gemm_77_bias, NULL),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &gemm_77_scratch0)
)

AI_LAYER_OBJ_DECLARE(
  gemm_77_layer, 77,
  CONV2D_TYPE, 0x0, NULL,
  conv2d, forward_pw_sssa8_ch,
  &gemm_77_chain,
  NULL, &eltwise_78_layer, AI_STATIC, 
  .groups = 1, 
  .filter_stride = AI_SHAPE_2D_INIT(1, 1), 
  .dilation = AI_SHAPE_2D_INIT(1, 1), 
  .filter_pad = AI_SHAPE_INIT(4, 0, 0, 0, 0), 
  .in_ch_format = AI_LAYER_FORMAT_CHANNEL_LAST_VALID, 
  .out_ch_format = AI_LAYER_FORMAT_CHANNEL_LAST_VALID, 
)

AI_TENSOR_CHAIN_OBJ_DECLARE(
  transpose_75_chain, AI_STATIC_CONST, 4,
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &gemm_73_0_0_transpose_75_conversion_output),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &transpose_75_output),
  AI_TENSOR_LIST_OBJ_EMPTY,
  AI_TENSOR_LIST_OBJ_EMPTY
)

AI_LAYER_OBJ_DECLARE(
  transpose_75_layer, 75,
  TRANSPOSE_TYPE, 0x0, NULL,
  transpose, forward_transpose,
  &transpose_75_chain,
  NULL, &gemm_77_layer, AI_STATIC, 
  .out_mapping = AI_SHAPE_INIT(6, AI_SHAPE_IN_CHANNEL, AI_SHAPE_CHANNEL, AI_SHAPE_HEIGHT, AI_SHAPE_WIDTH, AI_SHAPE_DEPTH, AI_SHAPE_EXTENSION), 
)

AI_TENSOR_CHAIN_OBJ_DECLARE(
  gemm_73_0_0_transpose_75_conversion_chain, AI_STATIC_CONST, 4,
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &gemm_73_output),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &gemm_73_0_0_transpose_75_conversion_output),
  AI_TENSOR_LIST_OBJ_EMPTY,
  AI_TENSOR_LIST_OBJ_EMPTY
)

AI_LAYER_OBJ_DECLARE(
  gemm_73_0_0_transpose_75_conversion_layer, 73,
  NL_TYPE, 0x0, NULL,
  nl, node_convert,
  &gemm_73_0_0_transpose_75_conversion_chain,
  NULL, &transpose_75_layer, AI_STATIC, 
)

AI_TENSOR_CHAIN_OBJ_DECLARE(
  gemm_73_chain, AI_STATIC_CONST, 4,
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 3, &nl_68_0_0_gemm_73_conversion_output, &transpose_72_0_1_gemm_73_conversion_output, &gemm_73_bias_0_conversion_output),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &gemm_73_output),
  AI_TENSOR_LIST_OBJ_EMPTY,
  AI_TENSOR_LIST_OBJ_EMPTY
)

AI_LAYER_OBJ_DECLARE(
  gemm_73_layer, 73,
  MATMUL_TYPE, 0x0, NULL,
  matmul, forward_matmul,
  &gemm_73_chain,
  NULL, &gemm_73_0_0_transpose_75_conversion_layer, AI_STATIC, 
  .alpha = 1.0, 
  .beta = 1.0, 
  .tA = 0, 
  .tB = 0, 
)

AI_TENSOR_CHAIN_OBJ_DECLARE(
  transpose_72_0_1_gemm_73_conversion_chain, AI_STATIC_CONST, 4,
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &transpose_72_output),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &transpose_72_0_1_gemm_73_conversion_output),
  AI_TENSOR_LIST_OBJ_EMPTY,
  AI_TENSOR_LIST_OBJ_EMPTY
)

AI_LAYER_OBJ_DECLARE(
  transpose_72_0_1_gemm_73_conversion_layer, 72,
  NL_TYPE, 0x0, NULL,
  nl, node_convert,
  &transpose_72_0_1_gemm_73_conversion_chain,
  NULL, &gemm_73_layer, AI_STATIC, 
)

AI_TENSOR_CHAIN_OBJ_DECLARE(
  transpose_72_chain, AI_STATIC_CONST, 4,
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &eltwise_71_output),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &transpose_72_output),
  AI_TENSOR_LIST_OBJ_EMPTY,
  AI_TENSOR_LIST_OBJ_EMPTY
)

AI_LAYER_OBJ_DECLARE(
  transpose_72_layer, 72,
  TRANSPOSE_TYPE, 0x0, NULL,
  transpose, forward_transpose,
  &transpose_72_chain,
  NULL, &transpose_72_0_1_gemm_73_conversion_layer, AI_STATIC, 
  .out_mapping = AI_SHAPE_INIT(6, AI_SHAPE_IN_CHANNEL, AI_SHAPE_CHANNEL, AI_SHAPE_HEIGHT, AI_SHAPE_WIDTH, AI_SHAPE_DEPTH, AI_SHAPE_EXTENSION), 
)

AI_TENSOR_CHAIN_OBJ_DECLARE(
  eltwise_71_chain, AI_STATIC_CONST, 4,
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 2, &gemm_69_output0, &tfl_pseudo_qconst12),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &eltwise_71_output),
  AI_TENSOR_LIST_OBJ_EMPTY,
  AI_TENSOR_LIST_OBJ_EMPTY
)

AI_LAYER_OBJ_DECLARE(
  eltwise_71_layer, 71,
  ELTWISE_INTEGER_TYPE, 0x0, NULL,
  eltwise_integer, forward_eltwise_integer_INT8,
  &eltwise_71_chain,
  NULL, &transpose_72_layer, AI_STATIC, 
  .operation = ai_sum_f32, 
  .buffer_operation = ai_sum_buffer_INT8, 
)

AI_TENSOR_CHAIN_OBJ_DECLARE(
  gemm_69_chain, AI_STATIC_CONST, 4,
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &eltwise_56_output),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &gemm_69_output),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 3, &gemm_69_weights, &gemm_6_bias, NULL),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &gemm_69_scratch0)
)

AI_LAYER_OBJ_DECLARE(
  gemm_69_layer, 69,
  CONV2D_TYPE, 0x0, NULL,
  conv2d, forward_pw_sssa8_ch,
  &gemm_69_chain,
  NULL, &eltwise_71_layer, AI_STATIC, 
  .groups = 1, 
  .filter_stride = AI_SHAPE_2D_INIT(1, 1), 
  .dilation = AI_SHAPE_2D_INIT(1, 1), 
  .filter_pad = AI_SHAPE_INIT(4, 0, 0, 0, 0), 
  .in_ch_format = AI_LAYER_FORMAT_CHANNEL_LAST_VALID, 
  .out_ch_format = AI_LAYER_FORMAT_CHANNEL_LAST_VALID, 
)

AI_TENSOR_CHAIN_OBJ_DECLARE(
  nl_68_0_0_gemm_73_conversion_chain, AI_STATIC_CONST, 4,
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &nl_68_output),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &nl_68_0_0_gemm_73_conversion_output),
  AI_TENSOR_LIST_OBJ_EMPTY,
  AI_TENSOR_LIST_OBJ_EMPTY
)

AI_LAYER_OBJ_DECLARE(
  nl_68_0_0_gemm_73_conversion_layer, 68,
  NL_TYPE, 0x0, NULL,
  nl, node_convert,
  &nl_68_0_0_gemm_73_conversion_chain,
  NULL, &gemm_69_layer, AI_STATIC, 
)


AI_STATIC_CONST ai_i32 nl_68_nl_params_data[] = { 2021908608, 21, -992 };
AI_ARRAY_OBJ_DECLARE(
    nl_68_nl_params, AI_ARRAY_FORMAT_S32,
    nl_68_nl_params_data, nl_68_nl_params_data, 3, AI_STATIC_CONST)
AI_TENSOR_CHAIN_OBJ_DECLARE(
  nl_68_chain, AI_STATIC_CONST, 4,
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &eltwise_66_output),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &nl_68_output),
  AI_TENSOR_LIST_OBJ_EMPTY,
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &nl_68_scratch0)
)

AI_LAYER_OBJ_DECLARE(
  nl_68_layer, 68,
  SM_TYPE, 0x0, NULL,
  sm, forward_sm_integer,
  &nl_68_chain,
  NULL, &nl_68_0_0_gemm_73_conversion_layer, AI_STATIC, 
  .nl_params = &nl_68_nl_params, 
  .axis = AI_SHAPE_CHANNEL, 
)

AI_TENSOR_CHAIN_OBJ_DECLARE(
  eltwise_66_chain, AI_STATIC_CONST, 4,
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 2, &gemm_65_0_0_eltwise_66_conversion_output, &tfl_pseudo_qconst31),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &eltwise_66_output),
  AI_TENSOR_LIST_OBJ_EMPTY,
  AI_TENSOR_LIST_OBJ_EMPTY
)

AI_LAYER_OBJ_DECLARE(
  eltwise_66_layer, 66,
  ELTWISE_INTEGER_TYPE, 0x0, NULL,
  eltwise_integer, forward_eltwise_integer_INT8,
  &eltwise_66_chain,
  NULL, &nl_68_layer, AI_STATIC, 
  .operation = ai_mul_f32, 
  .buffer_operation = ai_mul_buffer_INT8, 
)

AI_TENSOR_CHAIN_OBJ_DECLARE(
  gemm_65_0_0_eltwise_66_conversion_chain, AI_STATIC_CONST, 4,
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &gemm_65_output),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &gemm_65_0_0_eltwise_66_conversion_output),
  AI_TENSOR_LIST_OBJ_EMPTY,
  AI_TENSOR_LIST_OBJ_EMPTY
)

AI_LAYER_OBJ_DECLARE(
  gemm_65_0_0_eltwise_66_conversion_layer, 65,
  NL_TYPE, 0x0, NULL,
  nl, node_convert,
  &gemm_65_0_0_eltwise_66_conversion_chain,
  NULL, &eltwise_66_layer, AI_STATIC, 
)

AI_TENSOR_CHAIN_OBJ_DECLARE(
  gemm_65_chain, AI_STATIC_CONST, 4,
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 3, &transpose_63_0_0_gemm_65_conversion_output, &transpose_64_0_1_gemm_65_conversion_output, &gemm_65_bias_0_2_gemm_65_conversion_output),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &gemm_65_output),
  AI_TENSOR_LIST_OBJ_EMPTY,
  AI_TENSOR_LIST_OBJ_EMPTY
)

AI_LAYER_OBJ_DECLARE(
  gemm_65_layer, 65,
  MATMUL_TYPE, 0x0, NULL,
  matmul, forward_matmul,
  &gemm_65_chain,
  NULL, &gemm_65_0_0_eltwise_66_conversion_layer, AI_STATIC, 
  .alpha = 1.0, 
  .beta = 1.0, 
  .tA = 0, 
  .tB = 0, 
)

AI_TENSOR_CHAIN_OBJ_DECLARE(
  transpose_63_0_0_gemm_65_conversion_chain, AI_STATIC_CONST, 4,
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &transpose_63_output),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &transpose_63_0_0_gemm_65_conversion_output),
  AI_TENSOR_LIST_OBJ_EMPTY,
  AI_TENSOR_LIST_OBJ_EMPTY
)

AI_LAYER_OBJ_DECLARE(
  transpose_63_0_0_gemm_65_conversion_layer, 63,
  NL_TYPE, 0x0, NULL,
  nl, node_convert,
  &transpose_63_0_0_gemm_65_conversion_chain,
  NULL, &gemm_65_layer, AI_STATIC, 
)

AI_TENSOR_CHAIN_OBJ_DECLARE(
  transpose_63_chain, AI_STATIC_CONST, 4,
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &eltwise_62_output),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &transpose_63_output),
  AI_TENSOR_LIST_OBJ_EMPTY,
  AI_TENSOR_LIST_OBJ_EMPTY
)

AI_LAYER_OBJ_DECLARE(
  transpose_63_layer, 63,
  TRANSPOSE_TYPE, 0x0, NULL,
  transpose, forward_transpose,
  &transpose_63_chain,
  NULL, &transpose_63_0_0_gemm_65_conversion_layer, AI_STATIC, 
  .out_mapping = AI_SHAPE_INIT(6, AI_SHAPE_IN_CHANNEL, AI_SHAPE_CHANNEL, AI_SHAPE_HEIGHT, AI_SHAPE_WIDTH, AI_SHAPE_DEPTH, AI_SHAPE_EXTENSION), 
)

AI_TENSOR_CHAIN_OBJ_DECLARE(
  eltwise_62_chain, AI_STATIC_CONST, 4,
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 2, &gemm_60_output0, &tfl_pseudo_qconst14),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &eltwise_62_output),
  AI_TENSOR_LIST_OBJ_EMPTY,
  AI_TENSOR_LIST_OBJ_EMPTY
)

AI_LAYER_OBJ_DECLARE(
  eltwise_62_layer, 62,
  ELTWISE_INTEGER_TYPE, 0x0, NULL,
  eltwise_integer, forward_eltwise_integer_INT8,
  &eltwise_62_chain,
  NULL, &transpose_63_layer, AI_STATIC, 
  .operation = ai_sum_f32, 
  .buffer_operation = ai_sum_buffer_INT8, 
)

AI_TENSOR_CHAIN_OBJ_DECLARE(
  gemm_60_chain, AI_STATIC_CONST, 4,
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &eltwise_56_output),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &gemm_60_output),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 3, &gemm_60_weights, &gemm_6_bias, NULL),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &gemm_60_scratch0)
)

AI_LAYER_OBJ_DECLARE(
  gemm_60_layer, 60,
  CONV2D_TYPE, 0x0, NULL,
  conv2d, forward_pw_sssa8_ch,
  &gemm_60_chain,
  NULL, &eltwise_62_layer, AI_STATIC, 
  .groups = 1, 
  .filter_stride = AI_SHAPE_2D_INIT(1, 1), 
  .dilation = AI_SHAPE_2D_INIT(1, 1), 
  .filter_pad = AI_SHAPE_INIT(4, 0, 0, 0, 0), 
  .in_ch_format = AI_LAYER_FORMAT_CHANNEL_LAST_VALID, 
  .out_ch_format = AI_LAYER_FORMAT_CHANNEL_LAST_VALID, 
)

AI_TENSOR_CHAIN_OBJ_DECLARE(
  transpose_64_0_1_gemm_65_conversion_chain, AI_STATIC_CONST, 4,
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &transpose_64_output),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &transpose_64_0_1_gemm_65_conversion_output),
  AI_TENSOR_LIST_OBJ_EMPTY,
  AI_TENSOR_LIST_OBJ_EMPTY
)

AI_LAYER_OBJ_DECLARE(
  transpose_64_0_1_gemm_65_conversion_layer, 64,
  NL_TYPE, 0x0, NULL,
  nl, node_convert,
  &transpose_64_0_1_gemm_65_conversion_chain,
  NULL, &gemm_60_layer, AI_STATIC, 
)

AI_TENSOR_CHAIN_OBJ_DECLARE(
  transpose_64_chain, AI_STATIC_CONST, 4,
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &eltwise_59_output),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &transpose_64_output),
  AI_TENSOR_LIST_OBJ_EMPTY,
  AI_TENSOR_LIST_OBJ_EMPTY
)

AI_LAYER_OBJ_DECLARE(
  transpose_64_layer, 64,
  TRANSPOSE_TYPE, 0x0, NULL,
  transpose, forward_transpose,
  &transpose_64_chain,
  NULL, &transpose_64_0_1_gemm_65_conversion_layer, AI_STATIC, 
  .out_mapping = AI_SHAPE_INIT(6, AI_SHAPE_IN_CHANNEL, AI_SHAPE_HEIGHT, AI_SHAPE_CHANNEL, AI_SHAPE_WIDTH, AI_SHAPE_DEPTH, AI_SHAPE_EXTENSION), 
)

AI_TENSOR_CHAIN_OBJ_DECLARE(
  eltwise_59_chain, AI_STATIC_CONST, 4,
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 2, &gemm_57_output0, &tfl_pseudo_qconst16),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &eltwise_59_output),
  AI_TENSOR_LIST_OBJ_EMPTY,
  AI_TENSOR_LIST_OBJ_EMPTY
)

AI_LAYER_OBJ_DECLARE(
  eltwise_59_layer, 59,
  ELTWISE_INTEGER_TYPE, 0x0, NULL,
  eltwise_integer, forward_eltwise_integer_INT8,
  &eltwise_59_chain,
  NULL, &transpose_64_layer, AI_STATIC, 
  .operation = ai_sum_f32, 
  .buffer_operation = ai_sum_buffer_INT8, 
)

AI_TENSOR_CHAIN_OBJ_DECLARE(
  gemm_57_chain, AI_STATIC_CONST, 4,
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &eltwise_56_output),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &gemm_57_output),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 3, &gemm_57_weights, &gemm_6_bias, NULL),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &gemm_57_scratch0)
)

AI_LAYER_OBJ_DECLARE(
  gemm_57_layer, 57,
  CONV2D_TYPE, 0x0, NULL,
  conv2d, forward_pw_sssa8_ch,
  &gemm_57_chain,
  NULL, &eltwise_59_layer, AI_STATIC, 
  .groups = 1, 
  .filter_stride = AI_SHAPE_2D_INIT(1, 1), 
  .dilation = AI_SHAPE_2D_INIT(1, 1), 
  .filter_pad = AI_SHAPE_INIT(4, 0, 0, 0, 0), 
  .in_ch_format = AI_LAYER_FORMAT_CHANNEL_LAST_VALID, 
  .out_ch_format = AI_LAYER_FORMAT_CHANNEL_LAST_VALID, 
)

AI_TENSOR_CHAIN_OBJ_DECLARE(
  eltwise_56_chain, AI_STATIC_CONST, 4,
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 2, &eltwise_55_output, &eltwise_54_output),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &eltwise_56_output),
  AI_TENSOR_LIST_OBJ_EMPTY,
  AI_TENSOR_LIST_OBJ_EMPTY
)

AI_LAYER_OBJ_DECLARE(
  eltwise_56_layer, 56,
  ELTWISE_INTEGER_TYPE, 0x0, NULL,
  eltwise_integer, forward_eltwise_integer_INT8,
  &eltwise_56_chain,
  NULL, &gemm_57_layer, AI_STATIC, 
  .operation = ai_sum_f32, 
  .buffer_operation = ai_sum_buffer_INT8, 
)

AI_TENSOR_CHAIN_OBJ_DECLARE(
  eltwise_54_chain, AI_STATIC_CONST, 4,
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 2, &eltwise_53_output, &tfl_pseudo_qconst18),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &eltwise_54_output),
  AI_TENSOR_LIST_OBJ_EMPTY,
  AI_TENSOR_LIST_OBJ_EMPTY
)

AI_LAYER_OBJ_DECLARE(
  eltwise_54_layer, 54,
  ELTWISE_INTEGER_TYPE, 0x0, NULL,
  eltwise_integer, forward_eltwise_integer_INT8,
  &eltwise_54_chain,
  NULL, &eltwise_56_layer, AI_STATIC, 
  .operation = ai_sum_f32, 
  .buffer_operation = ai_sum_buffer_INT8, 
)

AI_TENSOR_CHAIN_OBJ_DECLARE(
  eltwise_53_chain, AI_STATIC_CONST, 4,
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 2, &conversion_47_output, &eltwise_52_output),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &eltwise_53_output),
  AI_TENSOR_LIST_OBJ_EMPTY,
  AI_TENSOR_LIST_OBJ_EMPTY
)

AI_LAYER_OBJ_DECLARE(
  eltwise_53_layer, 53,
  ELTWISE_INTEGER_TYPE, 0x0, NULL,
  eltwise_integer, forward_eltwise_integer_INT8,
  &eltwise_53_chain,
  NULL, &eltwise_54_layer, AI_STATIC, 
  .operation = ai_mul_f32, 
  .buffer_operation = ai_mul_buffer_INT8, 
)

AI_TENSOR_CHAIN_OBJ_DECLARE(
  conversion_47_chain, AI_STATIC_CONST, 4,
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &nl_46_output),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &conversion_47_output),
  AI_TENSOR_LIST_OBJ_EMPTY,
  AI_TENSOR_LIST_OBJ_EMPTY
)

AI_LAYER_OBJ_DECLARE(
  conversion_47_layer, 47,
  NL_TYPE, 0x0, NULL,
  nl, node_convert,
  &conversion_47_chain,
  NULL, &eltwise_53_layer, AI_STATIC, 
)

AI_TENSOR_CHAIN_OBJ_DECLARE(
  nl_46_chain, AI_STATIC_CONST, 4,
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &conversion_45_output),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &nl_46_output),
  AI_TENSOR_LIST_OBJ_EMPTY,
  AI_TENSOR_LIST_OBJ_EMPTY
)

AI_LAYER_OBJ_DECLARE(
  nl_46_layer, 46,
  NL_TYPE, 0x0, NULL,
  nl, forward_neg,
  &nl_46_chain,
  NULL, &conversion_47_layer, AI_STATIC, 
  .nl_params = NULL, 
)

AI_TENSOR_CHAIN_OBJ_DECLARE(
  conversion_45_chain, AI_STATIC_CONST, 4,
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &reduce_44_Mul_0_0_conversion_45_conversion_output),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &conversion_45_output),
  AI_TENSOR_LIST_OBJ_EMPTY,
  AI_TENSOR_LIST_OBJ_EMPTY
)

AI_LAYER_OBJ_DECLARE(
  conversion_45_layer, 45,
  NL_TYPE, 0x0, NULL,
  nl, node_convert,
  &conversion_45_chain,
  NULL, &nl_46_layer, AI_STATIC, 
)

AI_TENSOR_CHAIN_OBJ_DECLARE(
  eltwise_55_chain, AI_STATIC_CONST, 4,
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 2, &eltwise_43_output, &eltwise_52_output),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &eltwise_55_output),
  AI_TENSOR_LIST_OBJ_EMPTY,
  AI_TENSOR_LIST_OBJ_EMPTY
)

AI_LAYER_OBJ_DECLARE(
  eltwise_55_layer, 55,
  ELTWISE_INTEGER_TYPE, 0x0, NULL,
  eltwise_integer, forward_eltwise_integer_INT8,
  &eltwise_55_chain,
  NULL, &conversion_45_layer, AI_STATIC, 
  .operation = ai_mul_f32, 
  .buffer_operation = ai_mul_buffer_INT8, 
)

AI_TENSOR_CHAIN_OBJ_DECLARE(
  eltwise_52_chain, AI_STATIC_CONST, 4,
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 2, &nl_51_output, &tfl_pseudo_qconst19),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &eltwise_52_output),
  AI_TENSOR_LIST_OBJ_EMPTY,
  AI_TENSOR_LIST_OBJ_EMPTY
)

AI_LAYER_OBJ_DECLARE(
  eltwise_52_layer, 52,
  ELTWISE_INTEGER_TYPE, 0x0, NULL,
  eltwise_integer, forward_eltwise_integer_INT8,
  &eltwise_52_chain,
  NULL, &eltwise_55_layer, AI_STATIC, 
  .operation = ai_mul_f32, 
  .buffer_operation = ai_mul_buffer_INT8, 
)


AI_STATIC_CONST ai_i8 nl_51_nl_params_data[] = { -128, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 126, 125, 124, 123, 122, 121, 120, 119, 118, 118, 117, 116, 115, 114, 113, 112, 112, 111, 110, 109, 108, 108, 107, 106, 105, 104, 104, 103, 102, 102, 101, 100, 99, 99, 98, 97, 97, 96, 95, 95, 94, 93, 93, 92, 91, 91, 90, 89, 89, 88, 88, 87, 86, 86, 85, 85, 84, 84, 83, 82, 82, 81, 81, 80, 80, 79, 79, 78, 78, 77, 77, 76, 76, 75, 74, 74, 74, 73, 73, 72, 72, 71, 71, 70, 70, 69, 69, 68, 68, 67, 67, 67, 66, 66, 65, 65, 64, 64, 63, 63, 63, 62, 62, 61, 61, 61, 60, 60, 59, 59, 59, 58, 58, 57, 57, 57, 56, 56, 56, 55, 55, 54, 54, 54, 53, 53, 53 };
AI_ARRAY_OBJ_DECLARE(
    nl_51_nl_params, AI_ARRAY_FORMAT_S8,
    nl_51_nl_params_data, nl_51_nl_params_data, 256, AI_STATIC_CONST)
AI_TENSOR_CHAIN_OBJ_DECLARE(
  nl_51_chain, AI_STATIC_CONST, 4,
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &eltwise_50_output),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &nl_51_output),
  AI_TENSOR_LIST_OBJ_EMPTY,
  AI_TENSOR_LIST_OBJ_EMPTY
)

AI_LAYER_OBJ_DECLARE(
  nl_51_layer, 51,
  NL_TYPE, 0x0, NULL,
  nl, forward_nl_integer,
  &nl_51_chain,
  NULL, &eltwise_52_layer, AI_STATIC, 
  .nl_params = &nl_51_nl_params, 
)

AI_TENSOR_CHAIN_OBJ_DECLARE(
  eltwise_50_chain, AI_STATIC_CONST, 4,
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 2, &reduce_49_Mul_0_0_eltwise_50_conversion_output, &tfl_pseudo_qconst26),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &eltwise_50_output),
  AI_TENSOR_LIST_OBJ_EMPTY,
  AI_TENSOR_LIST_OBJ_EMPTY
)

AI_LAYER_OBJ_DECLARE(
  eltwise_50_layer, 50,
  ELTWISE_INTEGER_TYPE, 0x0, NULL,
  eltwise_integer, forward_eltwise_integer_INT8,
  &eltwise_50_chain,
  NULL, &nl_51_layer, AI_STATIC, 
  .operation = ai_sum_f32, 
  .buffer_operation = ai_sum_buffer_INT8, 
)

AI_TENSOR_CHAIN_OBJ_DECLARE(
  reduce_49_Mul_0_0_eltwise_50_conversion_chain, AI_STATIC_CONST, 4,
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &reduce_49_Mul_output),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &reduce_49_Mul_0_0_eltwise_50_conversion_output),
  AI_TENSOR_LIST_OBJ_EMPTY,
  AI_TENSOR_LIST_OBJ_EMPTY
)

AI_LAYER_OBJ_DECLARE(
  reduce_49_Mul_0_0_eltwise_50_conversion_layer, 49,
  NL_TYPE, 0x0, NULL,
  nl, node_convert,
  &reduce_49_Mul_0_0_eltwise_50_conversion_chain,
  NULL, &eltwise_50_layer, AI_STATIC, 
)

AI_TENSOR_CHAIN_OBJ_DECLARE(
  reduce_49_Mul_chain, AI_STATIC_CONST, 4,
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &reduce_49_output),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &reduce_49_Mul_output),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 2, &reduce_28_Mul_scale, &reduce_28_Mul_bias),
  AI_TENSOR_LIST_OBJ_EMPTY
)

AI_LAYER_OBJ_DECLARE(
  reduce_49_Mul_layer, 49,
  BN_TYPE, 0x0, NULL,
  bn, forward_bn,
  &reduce_49_Mul_chain,
  NULL, &reduce_49_Mul_0_0_eltwise_50_conversion_layer, AI_STATIC, 
)


AI_STATIC_CONST ai_float reduce_49_neutral_value_data[] = { 0.0f };
AI_ARRAY_OBJ_DECLARE(
    reduce_49_neutral_value, AI_ARRAY_FORMAT_FLOAT,
    reduce_49_neutral_value_data, reduce_49_neutral_value_data, 1, AI_STATIC_CONST)
AI_TENSOR_CHAIN_OBJ_DECLARE(
  reduce_49_chain, AI_STATIC_CONST, 4,
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &eltwise_48_output),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &reduce_49_output),
  AI_TENSOR_LIST_OBJ_EMPTY,
  AI_TENSOR_LIST_OBJ_EMPTY
)

AI_LAYER_OBJ_DECLARE(
  reduce_49_layer, 49,
  REDUCE_TYPE, 0x0, NULL,
  reduce, forward_reduce,
  &reduce_49_chain,
  NULL, &reduce_49_Mul_layer, AI_STATIC, 
  .operation = ai_sum, 
  .neutral_value = &reduce_49_neutral_value, 
)

AI_TENSOR_CHAIN_OBJ_DECLARE(
  eltwise_48_chain, AI_STATIC_CONST, 4,
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 2, &eltwise_43_0_0_reduce_44_conversion_output, &reduce_44_Mul_0_0_conversion_45_conversion_0_1_eltwise_48_conversion_output),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &eltwise_48_output),
  AI_TENSOR_LIST_OBJ_EMPTY,
  AI_TENSOR_LIST_OBJ_EMPTY
)

AI_LAYER_OBJ_DECLARE(
  eltwise_48_layer, 48,
  ELTWISE_TYPE, 0x0, NULL,
  eltwise, forward_eltwise,
  &eltwise_48_chain,
  NULL, &reduce_49_layer, AI_STATIC, 
  .operation = ai_squared_diff, 
  .buffer_operation = ai_squared_diff_buffer, 
)

AI_TENSOR_CHAIN_OBJ_DECLARE(
  reduce_44_Mul_0_0_conversion_45_conversion_0_1_eltwise_48_conversion_chain, AI_STATIC_CONST, 4,
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &reduce_44_Mul_0_0_conversion_45_conversion_output),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &reduce_44_Mul_0_0_conversion_45_conversion_0_1_eltwise_48_conversion_output),
  AI_TENSOR_LIST_OBJ_EMPTY,
  AI_TENSOR_LIST_OBJ_EMPTY
)

AI_LAYER_OBJ_DECLARE(
  reduce_44_Mul_0_0_conversion_45_conversion_0_1_eltwise_48_conversion_layer, 44,
  NL_TYPE, 0x0, NULL,
  nl, node_convert,
  &reduce_44_Mul_0_0_conversion_45_conversion_0_1_eltwise_48_conversion_chain,
  NULL, &eltwise_48_layer, AI_STATIC, 
)

AI_TENSOR_CHAIN_OBJ_DECLARE(
  reduce_44_Mul_0_0_conversion_45_conversion_chain, AI_STATIC_CONST, 4,
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &reduce_44_Mul_output),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &reduce_44_Mul_0_0_conversion_45_conversion_output),
  AI_TENSOR_LIST_OBJ_EMPTY,
  AI_TENSOR_LIST_OBJ_EMPTY
)

AI_LAYER_OBJ_DECLARE(
  reduce_44_Mul_0_0_conversion_45_conversion_layer, 44,
  NL_TYPE, 0x0, NULL,
  nl, node_convert,
  &reduce_44_Mul_0_0_conversion_45_conversion_chain,
  NULL, &reduce_44_Mul_0_0_conversion_45_conversion_0_1_eltwise_48_conversion_layer, AI_STATIC, 
)

AI_TENSOR_CHAIN_OBJ_DECLARE(
  reduce_44_Mul_chain, AI_STATIC_CONST, 4,
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &reduce_44_output),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &reduce_44_Mul_output),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 2, &reduce_28_Mul_scale, &reduce_28_Mul_bias),
  AI_TENSOR_LIST_OBJ_EMPTY
)

AI_LAYER_OBJ_DECLARE(
  reduce_44_Mul_layer, 44,
  BN_TYPE, 0x0, NULL,
  bn, forward_bn,
  &reduce_44_Mul_chain,
  NULL, &reduce_44_Mul_0_0_conversion_45_conversion_layer, AI_STATIC, 
)


AI_STATIC_CONST ai_float reduce_44_neutral_value_data[] = { 0.0f };
AI_ARRAY_OBJ_DECLARE(
    reduce_44_neutral_value, AI_ARRAY_FORMAT_FLOAT,
    reduce_44_neutral_value_data, reduce_44_neutral_value_data, 1, AI_STATIC_CONST)
AI_TENSOR_CHAIN_OBJ_DECLARE(
  reduce_44_chain, AI_STATIC_CONST, 4,
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &eltwise_43_0_0_reduce_44_conversion_output),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &reduce_44_output),
  AI_TENSOR_LIST_OBJ_EMPTY,
  AI_TENSOR_LIST_OBJ_EMPTY
)

AI_LAYER_OBJ_DECLARE(
  reduce_44_layer, 44,
  REDUCE_TYPE, 0x0, NULL,
  reduce, forward_reduce,
  &reduce_44_chain,
  NULL, &reduce_44_Mul_layer, AI_STATIC, 
  .operation = ai_sum, 
  .neutral_value = &reduce_44_neutral_value, 
)

AI_TENSOR_CHAIN_OBJ_DECLARE(
  eltwise_43_0_0_reduce_44_conversion_chain, AI_STATIC_CONST, 4,
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &eltwise_43_output),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &eltwise_43_0_0_reduce_44_conversion_output),
  AI_TENSOR_LIST_OBJ_EMPTY,
  AI_TENSOR_LIST_OBJ_EMPTY
)

AI_LAYER_OBJ_DECLARE(
  eltwise_43_0_0_reduce_44_conversion_layer, 43,
  NL_TYPE, 0x0, NULL,
  nl, node_convert,
  &eltwise_43_0_0_reduce_44_conversion_chain,
  NULL, &reduce_44_layer, AI_STATIC, 
)

AI_TENSOR_CHAIN_OBJ_DECLARE(
  eltwise_43_chain, AI_STATIC_CONST, 4,
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 2, &eltwise_40_output, &gemm_42_output),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &eltwise_43_output),
  AI_TENSOR_LIST_OBJ_EMPTY,
  AI_TENSOR_LIST_OBJ_EMPTY
)

AI_LAYER_OBJ_DECLARE(
  eltwise_43_layer, 43,
  ELTWISE_INTEGER_TYPE, 0x0, NULL,
  eltwise_integer, forward_eltwise_integer_INT8,
  &eltwise_43_chain,
  NULL, &eltwise_43_0_0_reduce_44_conversion_layer, AI_STATIC, 
  .operation = ai_sum_f32, 
  .buffer_operation = ai_sum_buffer_INT8, 
)

AI_TENSOR_CHAIN_OBJ_DECLARE(
  gemm_42_chain, AI_STATIC_CONST, 4,
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &gemm_41_output),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &gemm_42_output),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 3, &gemm_42_weights, &gemm_42_bias, NULL),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &gemm_42_scratch0)
)

AI_LAYER_OBJ_DECLARE(
  gemm_42_layer, 42,
  CONV2D_TYPE, 0x0, NULL,
  conv2d, forward_pw_sssa8_ch,
  &gemm_42_chain,
  NULL, &eltwise_43_layer, AI_STATIC, 
  .groups = 1, 
  .filter_stride = AI_SHAPE_2D_INIT(1, 1), 
  .dilation = AI_SHAPE_2D_INIT(1, 1), 
  .filter_pad = AI_SHAPE_INIT(4, 0, 0, 0, 0), 
  .in_ch_format = AI_LAYER_FORMAT_CHANNEL_LAST_VALID, 
  .out_ch_format = AI_LAYER_FORMAT_CHANNEL_LAST_VALID, 
)

AI_TENSOR_CHAIN_OBJ_DECLARE(
  gemm_41_chain, AI_STATIC_CONST, 4,
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &eltwise_40_output),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &gemm_41_output),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 3, &gemm_41_weights, &gemm_41_bias, NULL),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &gemm_41_scratch0)
)

AI_LAYER_OBJ_DECLARE(
  gemm_41_layer, 41,
  CONV2D_TYPE, 0x0, NULL,
  conv2d, forward_pw_sssa8_ch,
  &gemm_41_chain,
  NULL, &gemm_42_layer, AI_STATIC, 
  .groups = 1, 
  .filter_stride = AI_SHAPE_2D_INIT(1, 1), 
  .dilation = AI_SHAPE_2D_INIT(1, 1), 
  .filter_pad = AI_SHAPE_INIT(4, 0, 0, 0, 0), 
  .in_ch_format = AI_LAYER_FORMAT_CHANNEL_LAST_VALID, 
  .out_ch_format = AI_LAYER_FORMAT_CHANNEL_LAST_VALID, 
)

AI_TENSOR_CHAIN_OBJ_DECLARE(
  eltwise_40_chain, AI_STATIC_CONST, 4,
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 2, &eltwise_39_output, &eltwise_38_output),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &eltwise_40_output),
  AI_TENSOR_LIST_OBJ_EMPTY,
  AI_TENSOR_LIST_OBJ_EMPTY
)

AI_LAYER_OBJ_DECLARE(
  eltwise_40_layer, 40,
  ELTWISE_INTEGER_TYPE, 0x0, NULL,
  eltwise_integer, forward_eltwise_integer_INT8,
  &eltwise_40_chain,
  NULL, &gemm_41_layer, AI_STATIC, 
  .operation = ai_sum_f32, 
  .buffer_operation = ai_sum_buffer_INT8, 
)

AI_TENSOR_CHAIN_OBJ_DECLARE(
  eltwise_38_chain, AI_STATIC_CONST, 4,
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 2, &eltwise_37_output, &tfl_pseudo_qconst24),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &eltwise_38_output),
  AI_TENSOR_LIST_OBJ_EMPTY,
  AI_TENSOR_LIST_OBJ_EMPTY
)

AI_LAYER_OBJ_DECLARE(
  eltwise_38_layer, 38,
  ELTWISE_INTEGER_TYPE, 0x0, NULL,
  eltwise_integer, forward_eltwise_integer_INT8,
  &eltwise_38_chain,
  NULL, &eltwise_40_layer, AI_STATIC, 
  .operation = ai_sum_f32, 
  .buffer_operation = ai_sum_buffer_INT8, 
)

AI_TENSOR_CHAIN_OBJ_DECLARE(
  eltwise_37_chain, AI_STATIC_CONST, 4,
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 2, &conversion_31_output, &eltwise_36_output),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &eltwise_37_output),
  AI_TENSOR_LIST_OBJ_EMPTY,
  AI_TENSOR_LIST_OBJ_EMPTY
)

AI_LAYER_OBJ_DECLARE(
  eltwise_37_layer, 37,
  ELTWISE_INTEGER_TYPE, 0x0, NULL,
  eltwise_integer, forward_eltwise_integer_INT8,
  &eltwise_37_chain,
  NULL, &eltwise_38_layer, AI_STATIC, 
  .operation = ai_mul_f32, 
  .buffer_operation = ai_mul_buffer_INT8, 
)

AI_TENSOR_CHAIN_OBJ_DECLARE(
  conversion_31_chain, AI_STATIC_CONST, 4,
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &nl_30_output),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &conversion_31_output),
  AI_TENSOR_LIST_OBJ_EMPTY,
  AI_TENSOR_LIST_OBJ_EMPTY
)

AI_LAYER_OBJ_DECLARE(
  conversion_31_layer, 31,
  NL_TYPE, 0x0, NULL,
  nl, node_convert,
  &conversion_31_chain,
  NULL, &eltwise_37_layer, AI_STATIC, 
)

AI_TENSOR_CHAIN_OBJ_DECLARE(
  nl_30_chain, AI_STATIC_CONST, 4,
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &conversion_29_output),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &nl_30_output),
  AI_TENSOR_LIST_OBJ_EMPTY,
  AI_TENSOR_LIST_OBJ_EMPTY
)

AI_LAYER_OBJ_DECLARE(
  nl_30_layer, 30,
  NL_TYPE, 0x0, NULL,
  nl, forward_neg,
  &nl_30_chain,
  NULL, &conversion_31_layer, AI_STATIC, 
  .nl_params = NULL, 
)

AI_TENSOR_CHAIN_OBJ_DECLARE(
  conversion_29_chain, AI_STATIC_CONST, 4,
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &reduce_28_Mul_0_0_conversion_29_conversion_output),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &conversion_29_output),
  AI_TENSOR_LIST_OBJ_EMPTY,
  AI_TENSOR_LIST_OBJ_EMPTY
)

AI_LAYER_OBJ_DECLARE(
  conversion_29_layer, 29,
  NL_TYPE, 0x0, NULL,
  nl, node_convert,
  &conversion_29_chain,
  NULL, &nl_30_layer, AI_STATIC, 
)

AI_TENSOR_CHAIN_OBJ_DECLARE(
  eltwise_39_chain, AI_STATIC_CONST, 4,
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 2, &eltwise_27_output, &eltwise_36_output),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &eltwise_39_output),
  AI_TENSOR_LIST_OBJ_EMPTY,
  AI_TENSOR_LIST_OBJ_EMPTY
)

AI_LAYER_OBJ_DECLARE(
  eltwise_39_layer, 39,
  ELTWISE_INTEGER_TYPE, 0x0, NULL,
  eltwise_integer, forward_eltwise_integer_INT8,
  &eltwise_39_chain,
  NULL, &conversion_29_layer, AI_STATIC, 
  .operation = ai_mul_f32, 
  .buffer_operation = ai_mul_buffer_INT8, 
)

AI_TENSOR_CHAIN_OBJ_DECLARE(
  eltwise_36_chain, AI_STATIC_CONST, 4,
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 2, &nl_35_output, &tfl_pseudo_qconst25),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &eltwise_36_output),
  AI_TENSOR_LIST_OBJ_EMPTY,
  AI_TENSOR_LIST_OBJ_EMPTY
)

AI_LAYER_OBJ_DECLARE(
  eltwise_36_layer, 36,
  ELTWISE_INTEGER_TYPE, 0x0, NULL,
  eltwise_integer, forward_eltwise_integer_INT8,
  &eltwise_36_chain,
  NULL, &eltwise_39_layer, AI_STATIC, 
  .operation = ai_mul_f32, 
  .buffer_operation = ai_mul_buffer_INT8, 
)


AI_STATIC_CONST ai_i8 nl_35_nl_params_data[] = { -128, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 126, 125, 124, 122, 121, 120, 119, 117, 116, 115, 114, 113, 112, 110, 109, 108, 107, 106, 105, 104, 103, 102, 101, 100, 99, 98, 97, 96, 95, 95, 94, 93, 92, 91, 90, 89, 89, 88, 87, 86, 85, 85, 84, 83, 82, 81, 81, 80, 79, 79, 78, 77, 76, 76, 75, 74, 74, 73, 72, 72, 71, 70, 70, 69, 69, 68, 67, 67, 66, 66, 65, 64, 64, 63, 63, 62, 62, 61, 60, 60, 59, 59, 58, 58, 57, 57, 56, 56, 55, 55, 54, 54, 53, 53, 52, 52, 51, 51, 50, 50, 49, 49, 49, 48, 48, 47, 47, 46, 46, 46, 45, 45, 44, 44, 43, 43, 43, 42, 42, 41, 41, 41, 40, 40, 39, 39, 39, 38, 38, 38, 37, 37, 37, 36, 36, 35, 35, 35, 34, 34, 34, 33, 33, 33, 32, 32, 32, 31, 31, 31, 30, 30, 30, 29, 29, 29, 28, 28, 28, 28, 27 };
AI_ARRAY_OBJ_DECLARE(
    nl_35_nl_params, AI_ARRAY_FORMAT_S8,
    nl_35_nl_params_data, nl_35_nl_params_data, 256, AI_STATIC_CONST)
AI_TENSOR_CHAIN_OBJ_DECLARE(
  nl_35_chain, AI_STATIC_CONST, 4,
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &eltwise_34_output),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &nl_35_output),
  AI_TENSOR_LIST_OBJ_EMPTY,
  AI_TENSOR_LIST_OBJ_EMPTY
)

AI_LAYER_OBJ_DECLARE(
  nl_35_layer, 35,
  NL_TYPE, 0x0, NULL,
  nl, forward_nl_integer,
  &nl_35_chain,
  NULL, &eltwise_36_layer, AI_STATIC, 
  .nl_params = &nl_35_nl_params, 
)

AI_TENSOR_CHAIN_OBJ_DECLARE(
  eltwise_34_chain, AI_STATIC_CONST, 4,
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 2, &reduce_33_Mul_0_0_eltwise_34_conversion_output, &tfl_pseudo_qconst26),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &eltwise_34_output),
  AI_TENSOR_LIST_OBJ_EMPTY,
  AI_TENSOR_LIST_OBJ_EMPTY
)

AI_LAYER_OBJ_DECLARE(
  eltwise_34_layer, 34,
  ELTWISE_INTEGER_TYPE, 0x0, NULL,
  eltwise_integer, forward_eltwise_integer_INT8,
  &eltwise_34_chain,
  NULL, &nl_35_layer, AI_STATIC, 
  .operation = ai_sum_f32, 
  .buffer_operation = ai_sum_buffer_INT8, 
)

AI_TENSOR_CHAIN_OBJ_DECLARE(
  reduce_33_Mul_0_0_eltwise_34_conversion_chain, AI_STATIC_CONST, 4,
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &reduce_33_Mul_output),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &reduce_33_Mul_0_0_eltwise_34_conversion_output),
  AI_TENSOR_LIST_OBJ_EMPTY,
  AI_TENSOR_LIST_OBJ_EMPTY
)

AI_LAYER_OBJ_DECLARE(
  reduce_33_Mul_0_0_eltwise_34_conversion_layer, 33,
  NL_TYPE, 0x0, NULL,
  nl, node_convert,
  &reduce_33_Mul_0_0_eltwise_34_conversion_chain,
  NULL, &eltwise_34_layer, AI_STATIC, 
)

AI_TENSOR_CHAIN_OBJ_DECLARE(
  reduce_33_Mul_chain, AI_STATIC_CONST, 4,
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &reduce_33_output),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &reduce_33_Mul_output),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 2, &reduce_28_Mul_scale, &reduce_28_Mul_bias),
  AI_TENSOR_LIST_OBJ_EMPTY
)

AI_LAYER_OBJ_DECLARE(
  reduce_33_Mul_layer, 33,
  BN_TYPE, 0x0, NULL,
  bn, forward_bn,
  &reduce_33_Mul_chain,
  NULL, &reduce_33_Mul_0_0_eltwise_34_conversion_layer, AI_STATIC, 
)


AI_STATIC_CONST ai_float reduce_33_neutral_value_data[] = { 0.0f };
AI_ARRAY_OBJ_DECLARE(
    reduce_33_neutral_value, AI_ARRAY_FORMAT_FLOAT,
    reduce_33_neutral_value_data, reduce_33_neutral_value_data, 1, AI_STATIC_CONST)
AI_TENSOR_CHAIN_OBJ_DECLARE(
  reduce_33_chain, AI_STATIC_CONST, 4,
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &eltwise_32_output),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &reduce_33_output),
  AI_TENSOR_LIST_OBJ_EMPTY,
  AI_TENSOR_LIST_OBJ_EMPTY
)

AI_LAYER_OBJ_DECLARE(
  reduce_33_layer, 33,
  REDUCE_TYPE, 0x0, NULL,
  reduce, forward_reduce,
  &reduce_33_chain,
  NULL, &reduce_33_Mul_layer, AI_STATIC, 
  .operation = ai_sum, 
  .neutral_value = &reduce_33_neutral_value, 
)

AI_TENSOR_CHAIN_OBJ_DECLARE(
  eltwise_32_chain, AI_STATIC_CONST, 4,
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 2, &eltwise_27_0_0_reduce_28_conversion_output, &reduce_28_Mul_0_0_conversion_29_conversion_0_1_eltwise_32_conversion_output),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &eltwise_32_output),
  AI_TENSOR_LIST_OBJ_EMPTY,
  AI_TENSOR_LIST_OBJ_EMPTY
)

AI_LAYER_OBJ_DECLARE(
  eltwise_32_layer, 32,
  ELTWISE_TYPE, 0x0, NULL,
  eltwise, forward_eltwise,
  &eltwise_32_chain,
  NULL, &reduce_33_layer, AI_STATIC, 
  .operation = ai_squared_diff, 
  .buffer_operation = ai_squared_diff_buffer, 
)

AI_TENSOR_CHAIN_OBJ_DECLARE(
  reduce_28_Mul_0_0_conversion_29_conversion_0_1_eltwise_32_conversion_chain, AI_STATIC_CONST, 4,
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &reduce_28_Mul_0_0_conversion_29_conversion_output),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &reduce_28_Mul_0_0_conversion_29_conversion_0_1_eltwise_32_conversion_output),
  AI_TENSOR_LIST_OBJ_EMPTY,
  AI_TENSOR_LIST_OBJ_EMPTY
)

AI_LAYER_OBJ_DECLARE(
  reduce_28_Mul_0_0_conversion_29_conversion_0_1_eltwise_32_conversion_layer, 28,
  NL_TYPE, 0x0, NULL,
  nl, node_convert,
  &reduce_28_Mul_0_0_conversion_29_conversion_0_1_eltwise_32_conversion_chain,
  NULL, &eltwise_32_layer, AI_STATIC, 
)

AI_TENSOR_CHAIN_OBJ_DECLARE(
  reduce_28_Mul_0_0_conversion_29_conversion_chain, AI_STATIC_CONST, 4,
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &reduce_28_Mul_output),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &reduce_28_Mul_0_0_conversion_29_conversion_output),
  AI_TENSOR_LIST_OBJ_EMPTY,
  AI_TENSOR_LIST_OBJ_EMPTY
)

AI_LAYER_OBJ_DECLARE(
  reduce_28_Mul_0_0_conversion_29_conversion_layer, 28,
  NL_TYPE, 0x0, NULL,
  nl, node_convert,
  &reduce_28_Mul_0_0_conversion_29_conversion_chain,
  NULL, &reduce_28_Mul_0_0_conversion_29_conversion_0_1_eltwise_32_conversion_layer, AI_STATIC, 
)

AI_TENSOR_CHAIN_OBJ_DECLARE(
  reduce_28_Mul_chain, AI_STATIC_CONST, 4,
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &reduce_28_output),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &reduce_28_Mul_output),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 2, &reduce_28_Mul_scale, &reduce_28_Mul_bias),
  AI_TENSOR_LIST_OBJ_EMPTY
)

AI_LAYER_OBJ_DECLARE(
  reduce_28_Mul_layer, 28,
  BN_TYPE, 0x0, NULL,
  bn, forward_bn,
  &reduce_28_Mul_chain,
  NULL, &reduce_28_Mul_0_0_conversion_29_conversion_layer, AI_STATIC, 
)


AI_STATIC_CONST ai_float reduce_28_neutral_value_data[] = { 0.0f };
AI_ARRAY_OBJ_DECLARE(
    reduce_28_neutral_value, AI_ARRAY_FORMAT_FLOAT,
    reduce_28_neutral_value_data, reduce_28_neutral_value_data, 1, AI_STATIC_CONST)
AI_TENSOR_CHAIN_OBJ_DECLARE(
  reduce_28_chain, AI_STATIC_CONST, 4,
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &eltwise_27_0_0_reduce_28_conversion_output),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &reduce_28_output),
  AI_TENSOR_LIST_OBJ_EMPTY,
  AI_TENSOR_LIST_OBJ_EMPTY
)

AI_LAYER_OBJ_DECLARE(
  reduce_28_layer, 28,
  REDUCE_TYPE, 0x0, NULL,
  reduce, forward_reduce,
  &reduce_28_chain,
  NULL, &reduce_28_Mul_layer, AI_STATIC, 
  .operation = ai_sum, 
  .neutral_value = &reduce_28_neutral_value, 
)

AI_TENSOR_CHAIN_OBJ_DECLARE(
  eltwise_27_0_0_reduce_28_conversion_chain, AI_STATIC_CONST, 4,
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &eltwise_27_output),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &eltwise_27_0_0_reduce_28_conversion_output),
  AI_TENSOR_LIST_OBJ_EMPTY,
  AI_TENSOR_LIST_OBJ_EMPTY
)

AI_LAYER_OBJ_DECLARE(
  eltwise_27_0_0_reduce_28_conversion_layer, 27,
  NL_TYPE, 0x0, NULL,
  nl, node_convert,
  &eltwise_27_0_0_reduce_28_conversion_chain,
  NULL, &reduce_28_layer, AI_STATIC, 
)

AI_TENSOR_CHAIN_OBJ_DECLARE(
  eltwise_27_chain, AI_STATIC_CONST, 4,
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 2, &gather_5_output, &gemm_26_output),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &eltwise_27_output),
  AI_TENSOR_LIST_OBJ_EMPTY,
  AI_TENSOR_LIST_OBJ_EMPTY
)

AI_LAYER_OBJ_DECLARE(
  eltwise_27_layer, 27,
  ELTWISE_INTEGER_TYPE, 0x0, NULL,
  eltwise_integer, forward_eltwise_integer_INT8,
  &eltwise_27_chain,
  NULL, &eltwise_27_0_0_reduce_28_conversion_layer, AI_STATIC, 
  .operation = ai_sum_f32, 
  .buffer_operation = ai_sum_buffer_INT8, 
)

AI_TENSOR_CHAIN_OBJ_DECLARE(
  gemm_26_chain, AI_STATIC_CONST, 4,
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &transpose_24_output0),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &gemm_26_output),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 3, &gemm_26_weights, &gemm_26_bias, NULL),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &gemm_26_scratch0)
)

AI_LAYER_OBJ_DECLARE(
  gemm_26_layer, 26,
  CONV2D_TYPE, 0x0, NULL,
  conv2d, forward_pw_sssa8_ch,
  &gemm_26_chain,
  NULL, &eltwise_27_layer, AI_STATIC, 
  .groups = 1, 
  .filter_stride = AI_SHAPE_2D_INIT(1, 1), 
  .dilation = AI_SHAPE_2D_INIT(1, 1), 
  .filter_pad = AI_SHAPE_INIT(4, 0, 0, 0, 0), 
  .in_ch_format = AI_LAYER_FORMAT_CHANNEL_LAST_VALID, 
  .out_ch_format = AI_LAYER_FORMAT_CHANNEL_LAST_VALID, 
)

AI_TENSOR_CHAIN_OBJ_DECLARE(
  transpose_24_chain, AI_STATIC_CONST, 4,
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &gemm_22_0_0_transpose_24_conversion_output),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &transpose_24_output),
  AI_TENSOR_LIST_OBJ_EMPTY,
  AI_TENSOR_LIST_OBJ_EMPTY
)

AI_LAYER_OBJ_DECLARE(
  transpose_24_layer, 24,
  TRANSPOSE_TYPE, 0x0, NULL,
  transpose, forward_transpose,
  &transpose_24_chain,
  NULL, &gemm_26_layer, AI_STATIC, 
  .out_mapping = AI_SHAPE_INIT(6, AI_SHAPE_IN_CHANNEL, AI_SHAPE_CHANNEL, AI_SHAPE_HEIGHT, AI_SHAPE_WIDTH, AI_SHAPE_DEPTH, AI_SHAPE_EXTENSION), 
)

AI_TENSOR_CHAIN_OBJ_DECLARE(
  gemm_22_0_0_transpose_24_conversion_chain, AI_STATIC_CONST, 4,
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &gemm_22_output),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &gemm_22_0_0_transpose_24_conversion_output),
  AI_TENSOR_LIST_OBJ_EMPTY,
  AI_TENSOR_LIST_OBJ_EMPTY
)

AI_LAYER_OBJ_DECLARE(
  gemm_22_0_0_transpose_24_conversion_layer, 22,
  NL_TYPE, 0x0, NULL,
  nl, node_convert,
  &gemm_22_0_0_transpose_24_conversion_chain,
  NULL, &transpose_24_layer, AI_STATIC, 
)

AI_TENSOR_CHAIN_OBJ_DECLARE(
  gemm_22_chain, AI_STATIC_CONST, 4,
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 3, &nl_17_0_0_gemm_22_conversion_output, &transpose_21_0_1_gemm_22_conversion_output, &gemm_22_bias_0_2_gemm_22_conversion_output),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &gemm_22_output),
  AI_TENSOR_LIST_OBJ_EMPTY,
  AI_TENSOR_LIST_OBJ_EMPTY
)

AI_LAYER_OBJ_DECLARE(
  gemm_22_layer, 22,
  MATMUL_TYPE, 0x0, NULL,
  matmul, forward_matmul,
  &gemm_22_chain,
  NULL, &gemm_22_0_0_transpose_24_conversion_layer, AI_STATIC, 
  .alpha = 1.0, 
  .beta = 1.0, 
  .tA = 0, 
  .tB = 0, 
)

AI_TENSOR_CHAIN_OBJ_DECLARE(
  transpose_21_0_1_gemm_22_conversion_chain, AI_STATIC_CONST, 4,
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &transpose_21_output),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &transpose_21_0_1_gemm_22_conversion_output),
  AI_TENSOR_LIST_OBJ_EMPTY,
  AI_TENSOR_LIST_OBJ_EMPTY
)

AI_LAYER_OBJ_DECLARE(
  transpose_21_0_1_gemm_22_conversion_layer, 21,
  NL_TYPE, 0x0, NULL,
  nl, node_convert,
  &transpose_21_0_1_gemm_22_conversion_chain,
  NULL, &gemm_22_layer, AI_STATIC, 
)

AI_TENSOR_CHAIN_OBJ_DECLARE(
  transpose_21_chain, AI_STATIC_CONST, 4,
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &eltwise_20_output),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &transpose_21_output),
  AI_TENSOR_LIST_OBJ_EMPTY,
  AI_TENSOR_LIST_OBJ_EMPTY
)

AI_LAYER_OBJ_DECLARE(
  transpose_21_layer, 21,
  TRANSPOSE_TYPE, 0x0, NULL,
  transpose, forward_transpose,
  &transpose_21_chain,
  NULL, &transpose_21_0_1_gemm_22_conversion_layer, AI_STATIC, 
  .out_mapping = AI_SHAPE_INIT(6, AI_SHAPE_IN_CHANNEL, AI_SHAPE_CHANNEL, AI_SHAPE_HEIGHT, AI_SHAPE_WIDTH, AI_SHAPE_DEPTH, AI_SHAPE_EXTENSION), 
)

AI_TENSOR_CHAIN_OBJ_DECLARE(
  eltwise_20_chain, AI_STATIC_CONST, 4,
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 2, &gemm_18_output0, &tfl_pseudo_qconst29),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &eltwise_20_output),
  AI_TENSOR_LIST_OBJ_EMPTY,
  AI_TENSOR_LIST_OBJ_EMPTY
)

AI_LAYER_OBJ_DECLARE(
  eltwise_20_layer, 20,
  ELTWISE_INTEGER_TYPE, 0x0, NULL,
  eltwise_integer, forward_eltwise_integer_INT8,
  &eltwise_20_chain,
  NULL, &transpose_21_layer, AI_STATIC, 
  .operation = ai_sum_f32, 
  .buffer_operation = ai_sum_buffer_INT8, 
)

AI_TENSOR_CHAIN_OBJ_DECLARE(
  gemm_18_chain, AI_STATIC_CONST, 4,
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &gather_5_output),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &gemm_18_output),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 3, &gemm_18_weights, &gemm_6_bias, NULL),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &gemm_18_scratch0)
)

AI_LAYER_OBJ_DECLARE(
  gemm_18_layer, 18,
  CONV2D_TYPE, 0x0, NULL,
  conv2d, forward_pw_sssa8_ch,
  &gemm_18_chain,
  NULL, &eltwise_20_layer, AI_STATIC, 
  .groups = 1, 
  .filter_stride = AI_SHAPE_2D_INIT(1, 1), 
  .dilation = AI_SHAPE_2D_INIT(1, 1), 
  .filter_pad = AI_SHAPE_INIT(4, 0, 0, 0, 0), 
  .in_ch_format = AI_LAYER_FORMAT_CHANNEL_LAST_VALID, 
  .out_ch_format = AI_LAYER_FORMAT_CHANNEL_LAST_VALID, 
)

AI_TENSOR_CHAIN_OBJ_DECLARE(
  nl_17_0_0_gemm_22_conversion_chain, AI_STATIC_CONST, 4,
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &nl_17_output),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &nl_17_0_0_gemm_22_conversion_output),
  AI_TENSOR_LIST_OBJ_EMPTY,
  AI_TENSOR_LIST_OBJ_EMPTY
)

AI_LAYER_OBJ_DECLARE(
  nl_17_0_0_gemm_22_conversion_layer, 17,
  NL_TYPE, 0x0, NULL,
  nl, node_convert,
  &nl_17_0_0_gemm_22_conversion_chain,
  NULL, &gemm_18_layer, AI_STATIC, 
)


AI_STATIC_CONST ai_i32 nl_17_nl_params_data[] = { 1501763072, 12, -507904 };
AI_ARRAY_OBJ_DECLARE(
    nl_17_nl_params, AI_ARRAY_FORMAT_S32,
    nl_17_nl_params_data, nl_17_nl_params_data, 3, AI_STATIC_CONST)
AI_TENSOR_CHAIN_OBJ_DECLARE(
  nl_17_chain, AI_STATIC_CONST, 4,
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &eltwise_15_output),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &nl_17_output),
  AI_TENSOR_LIST_OBJ_EMPTY,
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &nl_17_scratch0)
)

AI_LAYER_OBJ_DECLARE(
  nl_17_layer, 17,
  SM_TYPE, 0x0, NULL,
  sm, forward_sm_integer,
  &nl_17_chain,
  NULL, &nl_17_0_0_gemm_22_conversion_layer, AI_STATIC, 
  .nl_params = &nl_17_nl_params, 
  .axis = AI_SHAPE_CHANNEL, 
)

AI_TENSOR_CHAIN_OBJ_DECLARE(
  eltwise_15_chain, AI_STATIC_CONST, 4,
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 2, &gemm_14_0_0_eltwise_15_conversion_output, &tfl_pseudo_qconst31),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &eltwise_15_output),
  AI_TENSOR_LIST_OBJ_EMPTY,
  AI_TENSOR_LIST_OBJ_EMPTY
)

AI_LAYER_OBJ_DECLARE(
  eltwise_15_layer, 15,
  ELTWISE_INTEGER_TYPE, 0x0, NULL,
  eltwise_integer, forward_eltwise_integer_INT8,
  &eltwise_15_chain,
  NULL, &nl_17_layer, AI_STATIC, 
  .operation = ai_mul_f32, 
  .buffer_operation = ai_mul_buffer_INT8, 
)

AI_TENSOR_CHAIN_OBJ_DECLARE(
  gemm_14_0_0_eltwise_15_conversion_chain, AI_STATIC_CONST, 4,
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &gemm_14_output),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &gemm_14_0_0_eltwise_15_conversion_output),
  AI_TENSOR_LIST_OBJ_EMPTY,
  AI_TENSOR_LIST_OBJ_EMPTY
)

AI_LAYER_OBJ_DECLARE(
  gemm_14_0_0_eltwise_15_conversion_layer, 14,
  NL_TYPE, 0x0, NULL,
  nl, node_convert,
  &gemm_14_0_0_eltwise_15_conversion_chain,
  NULL, &eltwise_15_layer, AI_STATIC, 
)

AI_TENSOR_CHAIN_OBJ_DECLARE(
  gemm_14_chain, AI_STATIC_CONST, 4,
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 3, &transpose_12_0_0_gemm_14_conversion_output, &transpose_13_0_1_gemm_14_conversion_output, &gemm_14_bias_0_2_gemm_14_conversion_output),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &gemm_14_output),
  AI_TENSOR_LIST_OBJ_EMPTY,
  AI_TENSOR_LIST_OBJ_EMPTY
)

AI_LAYER_OBJ_DECLARE(
  gemm_14_layer, 14,
  MATMUL_TYPE, 0x0, NULL,
  matmul, forward_matmul,
  &gemm_14_chain,
  NULL, &gemm_14_0_0_eltwise_15_conversion_layer, AI_STATIC, 
  .alpha = 1.0, 
  .beta = 1.0, 
  .tA = 0, 
  .tB = 0, 
)

AI_TENSOR_CHAIN_OBJ_DECLARE(
  transpose_12_0_0_gemm_14_conversion_chain, AI_STATIC_CONST, 4,
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &transpose_12_output),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &transpose_12_0_0_gemm_14_conversion_output),
  AI_TENSOR_LIST_OBJ_EMPTY,
  AI_TENSOR_LIST_OBJ_EMPTY
)

AI_LAYER_OBJ_DECLARE(
  transpose_12_0_0_gemm_14_conversion_layer, 12,
  NL_TYPE, 0x0, NULL,
  nl, node_convert,
  &transpose_12_0_0_gemm_14_conversion_chain,
  NULL, &gemm_14_layer, AI_STATIC, 
)

AI_TENSOR_CHAIN_OBJ_DECLARE(
  transpose_12_chain, AI_STATIC_CONST, 4,
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &eltwise_11_output),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &transpose_12_output),
  AI_TENSOR_LIST_OBJ_EMPTY,
  AI_TENSOR_LIST_OBJ_EMPTY
)

AI_LAYER_OBJ_DECLARE(
  transpose_12_layer, 12,
  TRANSPOSE_TYPE, 0x0, NULL,
  transpose, forward_transpose,
  &transpose_12_chain,
  NULL, &transpose_12_0_0_gemm_14_conversion_layer, AI_STATIC, 
  .out_mapping = AI_SHAPE_INIT(6, AI_SHAPE_IN_CHANNEL, AI_SHAPE_CHANNEL, AI_SHAPE_HEIGHT, AI_SHAPE_WIDTH, AI_SHAPE_DEPTH, AI_SHAPE_EXTENSION), 
)

AI_TENSOR_CHAIN_OBJ_DECLARE(
  eltwise_11_chain, AI_STATIC_CONST, 4,
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 2, &gemm_9_output0, &tfl_pseudo_qconst32),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &eltwise_11_output),
  AI_TENSOR_LIST_OBJ_EMPTY,
  AI_TENSOR_LIST_OBJ_EMPTY
)

AI_LAYER_OBJ_DECLARE(
  eltwise_11_layer, 11,
  ELTWISE_INTEGER_TYPE, 0x0, NULL,
  eltwise_integer, forward_eltwise_integer_INT8,
  &eltwise_11_chain,
  NULL, &transpose_12_layer, AI_STATIC, 
  .operation = ai_sum_f32, 
  .buffer_operation = ai_sum_buffer_INT8, 
)

AI_TENSOR_CHAIN_OBJ_DECLARE(
  gemm_9_chain, AI_STATIC_CONST, 4,
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &gather_5_output),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &gemm_9_output),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 3, &gemm_9_weights, &gemm_6_bias, NULL),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &gemm_9_scratch0)
)

AI_LAYER_OBJ_DECLARE(
  gemm_9_layer, 9,
  CONV2D_TYPE, 0x0, NULL,
  conv2d, forward_pw_sssa8_ch,
  &gemm_9_chain,
  NULL, &eltwise_11_layer, AI_STATIC, 
  .groups = 1, 
  .filter_stride = AI_SHAPE_2D_INIT(1, 1), 
  .dilation = AI_SHAPE_2D_INIT(1, 1), 
  .filter_pad = AI_SHAPE_INIT(4, 0, 0, 0, 0), 
  .in_ch_format = AI_LAYER_FORMAT_CHANNEL_LAST_VALID, 
  .out_ch_format = AI_LAYER_FORMAT_CHANNEL_LAST_VALID, 
)

AI_TENSOR_CHAIN_OBJ_DECLARE(
  transpose_13_0_1_gemm_14_conversion_chain, AI_STATIC_CONST, 4,
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &transpose_13_output),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &transpose_13_0_1_gemm_14_conversion_output),
  AI_TENSOR_LIST_OBJ_EMPTY,
  AI_TENSOR_LIST_OBJ_EMPTY
)

AI_LAYER_OBJ_DECLARE(
  transpose_13_0_1_gemm_14_conversion_layer, 13,
  NL_TYPE, 0x0, NULL,
  nl, node_convert,
  &transpose_13_0_1_gemm_14_conversion_chain,
  NULL, &gemm_9_layer, AI_STATIC, 
)

AI_TENSOR_CHAIN_OBJ_DECLARE(
  transpose_13_chain, AI_STATIC_CONST, 4,
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &eltwise_8_output),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &transpose_13_output),
  AI_TENSOR_LIST_OBJ_EMPTY,
  AI_TENSOR_LIST_OBJ_EMPTY
)

AI_LAYER_OBJ_DECLARE(
  transpose_13_layer, 13,
  TRANSPOSE_TYPE, 0x0, NULL,
  transpose, forward_transpose,
  &transpose_13_chain,
  NULL, &transpose_13_0_1_gemm_14_conversion_layer, AI_STATIC, 
  .out_mapping = AI_SHAPE_INIT(6, AI_SHAPE_IN_CHANNEL, AI_SHAPE_HEIGHT, AI_SHAPE_CHANNEL, AI_SHAPE_WIDTH, AI_SHAPE_DEPTH, AI_SHAPE_EXTENSION), 
)

AI_TENSOR_CHAIN_OBJ_DECLARE(
  eltwise_8_chain, AI_STATIC_CONST, 4,
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 2, &gemm_6_output0, &tfl_pseudo_qconst34),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &eltwise_8_output),
  AI_TENSOR_LIST_OBJ_EMPTY,
  AI_TENSOR_LIST_OBJ_EMPTY
)

AI_LAYER_OBJ_DECLARE(
  eltwise_8_layer, 8,
  ELTWISE_INTEGER_TYPE, 0x0, NULL,
  eltwise_integer, forward_eltwise_integer_INT8,
  &eltwise_8_chain,
  NULL, &transpose_13_layer, AI_STATIC, 
  .operation = ai_sum_f32, 
  .buffer_operation = ai_sum_buffer_INT8, 
)

AI_TENSOR_CHAIN_OBJ_DECLARE(
  gemm_6_chain, AI_STATIC_CONST, 4,
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &gather_5_output),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &gemm_6_output),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 3, &gemm_6_weights, &gemm_6_bias, NULL),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &gemm_6_scratch0)
)

AI_LAYER_OBJ_DECLARE(
  gemm_6_layer, 6,
  CONV2D_TYPE, 0x0, NULL,
  conv2d, forward_pw_sssa8_ch,
  &gemm_6_chain,
  NULL, &eltwise_8_layer, AI_STATIC, 
  .groups = 1, 
  .filter_stride = AI_SHAPE_2D_INIT(1, 1), 
  .dilation = AI_SHAPE_2D_INIT(1, 1), 
  .filter_pad = AI_SHAPE_INIT(4, 0, 0, 0, 0), 
  .in_ch_format = AI_LAYER_FORMAT_CHANNEL_LAST_VALID, 
  .out_ch_format = AI_LAYER_FORMAT_CHANNEL_LAST_VALID, 
)

AI_TENSOR_CHAIN_OBJ_DECLARE(
  gather_5_chain, AI_STATIC_CONST, 4,
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 2, &tfl_pseudo_qconst36, &where_4_output),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &gather_5_output),
  AI_TENSOR_LIST_OBJ_EMPTY,
  AI_TENSOR_LIST_OBJ_EMPTY
)

AI_LAYER_OBJ_DECLARE(
  gather_5_layer, 5,
  GATHER_TYPE, 0x0, NULL,
  gather, forward_gather,
  &gather_5_chain,
  NULL, &gemm_6_layer, AI_STATIC, 
  .axis = AI_SHAPE_HEIGHT, 
)


AI_STATIC_CONST ai_u8 where_4_shapes_len_data[] = { 1, 1, 1, 1 };
AI_ARRAY_OBJ_DECLARE(
    where_4_shapes_len, AI_ARRAY_FORMAT_U8,
    where_4_shapes_len_data, where_4_shapes_len_data, 4, AI_STATIC_CONST)
AI_TENSOR_CHAIN_OBJ_DECLARE(
  where_4_chain, AI_STATIC_CONST, 4,
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 3, &eltwise_2_output, &eltwise_3_output, &cast_1_output),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &where_4_output),
  AI_TENSOR_LIST_OBJ_EMPTY,
  AI_TENSOR_LIST_OBJ_EMPTY
)

AI_LAYER_OBJ_DECLARE(
  where_4_layer, 4,
  WHERE_TYPE, 0x0, NULL,
  where, forward_where,
  &where_4_chain,
  NULL, &gather_5_layer, AI_STATIC, 
  .shapes_len = &where_4_shapes_len, 
  .channel_first = 0, 
)

AI_TENSOR_CHAIN_OBJ_DECLARE(
  eltwise_2_chain, AI_STATIC_CONST, 4,
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 2, &cast_1_output, &arith_constant),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &eltwise_2_output),
  AI_TENSOR_LIST_OBJ_EMPTY,
  AI_TENSOR_LIST_OBJ_EMPTY
)

AI_LAYER_OBJ_DECLARE(
  eltwise_2_layer, 2,
  ELTWISE_TYPE, 0x0, NULL,
  eltwise, forward_eltwise,
  &eltwise_2_chain,
  NULL, &where_4_layer, AI_STATIC, 
  .operation = ai_less_s32, 
  .buffer_operation = ai_less_buffer_s32, 
)

AI_TENSOR_CHAIN_OBJ_DECLARE(
  eltwise_3_chain, AI_STATIC_CONST, 4,
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 2, &cast_1_output, &arith_constant1),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &eltwise_3_output),
  AI_TENSOR_LIST_OBJ_EMPTY,
  AI_TENSOR_LIST_OBJ_EMPTY
)

AI_LAYER_OBJ_DECLARE(
  eltwise_3_layer, 3,
  ELTWISE_TYPE, 0x0, NULL,
  eltwise, forward_eltwise,
  &eltwise_3_chain,
  NULL, &eltwise_2_layer, AI_STATIC, 
  .operation = ai_sum_s32, 
  .buffer_operation = ai_sum_buffer_s32, 
)

AI_TENSOR_CHAIN_OBJ_DECLARE(
  cast_1_chain, AI_STATIC_CONST, 4,
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &conversion_0_output),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &cast_1_output),
  AI_TENSOR_LIST_OBJ_EMPTY,
  AI_TENSOR_LIST_OBJ_EMPTY
)

AI_LAYER_OBJ_DECLARE(
  cast_1_layer, 1,
  CAST_TYPE, 0x0, NULL,
  cast, forward_cast,
  &cast_1_chain,
  NULL, &eltwise_3_layer, AI_STATIC, 
  .to_format = AI_ARRAY_FORMAT_S32, 
)

AI_TENSOR_CHAIN_OBJ_DECLARE(
  conversion_0_chain, AI_STATIC_CONST, 4,
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &serving_default_keras_tensor_760_output),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &conversion_0_output),
  AI_TENSOR_LIST_OBJ_EMPTY,
  AI_TENSOR_LIST_OBJ_EMPTY
)

AI_LAYER_OBJ_DECLARE(
  conversion_0_layer, 0,
  NL_TYPE, 0x0, NULL,
  nl, node_convert,
  &conversion_0_chain,
  NULL, &cast_1_layer, AI_STATIC, 
)

AI_TENSOR_CHAIN_OBJ_DECLARE(
  gemm_14_bias_0_2_gemm_14_conversion_chain, AI_STATIC_CONST, 4,
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &gemm_14_bias),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &gemm_14_bias_0_2_gemm_14_conversion_output),
  AI_TENSOR_LIST_OBJ_EMPTY,
  AI_TENSOR_LIST_OBJ_EMPTY
)

AI_LAYER_OBJ_DECLARE(
  gemm_14_bias_0_2_gemm_14_conversion_layer, 14,
  NL_TYPE, 0x0, NULL,
  nl, node_convert,
  &gemm_14_bias_0_2_gemm_14_conversion_chain,
  NULL, &conversion_0_layer, AI_STATIC, 
)

AI_TENSOR_CHAIN_OBJ_DECLARE(
  gemm_22_bias_0_2_gemm_22_conversion_chain, AI_STATIC_CONST, 4,
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &gemm_22_bias),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &gemm_22_bias_0_2_gemm_22_conversion_output),
  AI_TENSOR_LIST_OBJ_EMPTY,
  AI_TENSOR_LIST_OBJ_EMPTY
)

AI_LAYER_OBJ_DECLARE(
  gemm_22_bias_0_2_gemm_22_conversion_layer, 22,
  NL_TYPE, 0x0, NULL,
  nl, node_convert,
  &gemm_22_bias_0_2_gemm_22_conversion_chain,
  NULL, &gemm_14_bias_0_2_gemm_14_conversion_layer, AI_STATIC, 
)

AI_TENSOR_CHAIN_OBJ_DECLARE(
  gemm_65_bias_0_2_gemm_65_conversion_chain, AI_STATIC_CONST, 4,
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &gemm_65_bias),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &gemm_65_bias_0_2_gemm_65_conversion_output),
  AI_TENSOR_LIST_OBJ_EMPTY,
  AI_TENSOR_LIST_OBJ_EMPTY
)

AI_LAYER_OBJ_DECLARE(
  gemm_65_bias_0_2_gemm_65_conversion_layer, 65,
  NL_TYPE, 0x0, NULL,
  nl, node_convert,
  &gemm_65_bias_0_2_gemm_65_conversion_chain,
  NULL, &gemm_22_bias_0_2_gemm_22_conversion_layer, AI_STATIC, 
)

AI_TENSOR_CHAIN_OBJ_DECLARE(
  gemm_73_bias_0_conversion_chain, AI_STATIC_CONST, 4,
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &gemm_73_bias),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &gemm_73_bias_0_conversion_output),
  AI_TENSOR_LIST_OBJ_EMPTY,
  AI_TENSOR_LIST_OBJ_EMPTY
)

AI_LAYER_OBJ_DECLARE(
  gemm_73_bias_0_conversion_layer, 73,
  NL_TYPE, 0x0, NULL,
  nl, node_convert,
  &gemm_73_bias_0_conversion_chain,
  NULL, &gemm_65_bias_0_2_gemm_65_conversion_layer, AI_STATIC, 
)


#if (AI_TOOLS_API_VERSION < AI_TOOLS_API_VERSION_1_5)

AI_NETWORK_OBJ_DECLARE(
  AI_NET_OBJ_INSTANCE, AI_STATIC,
  AI_BUFFER_INIT(AI_FLAG_NONE,  AI_BUFFER_FORMAT_U8,
    AI_BUFFER_SHAPE_INIT(AI_SHAPE_BCWH, 4, 1, 33340, 1, 1),
    33340, NULL, NULL),
  AI_BUFFER_INIT(AI_FLAG_NONE,  AI_BUFFER_FORMAT_U8,
    AI_BUFFER_SHAPE_INIT(AI_SHAPE_BCWH, 4, 1, 2936, 1, 1),
    2936, NULL, NULL),
  AI_TENSOR_LIST_IO_OBJ_INIT(AI_FLAG_NONE, AI_NETWORK_IN_NUM, &serving_default_keras_tensor_760_output),
  AI_TENSOR_LIST_IO_OBJ_INIT(AI_FLAG_NONE, AI_NETWORK_OUT_NUM, &nl_110_output),
  &gemm_73_bias_0_conversion_layer, 0xaa89cd0e, NULL)

#else

AI_NETWORK_OBJ_DECLARE(
  AI_NET_OBJ_INSTANCE, AI_STATIC,
  AI_BUFFER_ARRAY_OBJ_INIT_STATIC(
  	AI_FLAG_NONE, 1,
    AI_BUFFER_INIT(AI_FLAG_NONE,  AI_BUFFER_FORMAT_U8,
      AI_BUFFER_SHAPE_INIT(AI_SHAPE_BCWH, 4, 1, 33340, 1, 1),
      33340, NULL, NULL)
  ),
  AI_BUFFER_ARRAY_OBJ_INIT_STATIC(
  	AI_FLAG_NONE, 1,
    AI_BUFFER_INIT(AI_FLAG_NONE,  AI_BUFFER_FORMAT_U8,
      AI_BUFFER_SHAPE_INIT(AI_SHAPE_BCWH, 4, 1, 2936, 1, 1),
      2936, NULL, NULL)
  ),
  AI_TENSOR_LIST_IO_OBJ_INIT(AI_FLAG_NONE, AI_NETWORK_IN_NUM, &serving_default_keras_tensor_760_output),
  AI_TENSOR_LIST_IO_OBJ_INIT(AI_FLAG_NONE, AI_NETWORK_OUT_NUM, &nl_110_output),
  &gemm_73_bias_0_conversion_layer, 0xaa89cd0e, NULL)

#endif	/*(AI_TOOLS_API_VERSION < AI_TOOLS_API_VERSION_1_5)*/



/******************************************************************************/
AI_DECLARE_STATIC
ai_bool network_configure_activations(
  ai_network* net_ctx, const ai_network_params* params)
{
  AI_ASSERT(net_ctx)

  if (ai_platform_get_activations_map(g_network_activations_map, 1, params)) {
    /* Updating activations (byte) offsets */
    
    serving_default_keras_tensor_760_output_array.data = AI_PTR(g_network_activations_map[0] + 1456);
    serving_default_keras_tensor_760_output_array.data_start = AI_PTR(g_network_activations_map[0] + 1456);
    gemm_73_bias_0_conversion_output_array.data = AI_PTR(g_network_activations_map[0] + 1452);
    gemm_73_bias_0_conversion_output_array.data_start = AI_PTR(g_network_activations_map[0] + 1452);
    gemm_65_bias_0_2_gemm_65_conversion_output_array.data = AI_PTR(g_network_activations_map[0] + 1448);
    gemm_65_bias_0_2_gemm_65_conversion_output_array.data_start = AI_PTR(g_network_activations_map[0] + 1448);
    gemm_22_bias_0_2_gemm_22_conversion_output_array.data = AI_PTR(g_network_activations_map[0] + 1444);
    gemm_22_bias_0_2_gemm_22_conversion_output_array.data_start = AI_PTR(g_network_activations_map[0] + 1444);
    gemm_14_bias_0_2_gemm_14_conversion_output_array.data = AI_PTR(g_network_activations_map[0] + 1440);
    gemm_14_bias_0_2_gemm_14_conversion_output_array.data_start = AI_PTR(g_network_activations_map[0] + 1440);
    conversion_0_output_array.data = AI_PTR(g_network_activations_map[0] + 1420);
    conversion_0_output_array.data_start = AI_PTR(g_network_activations_map[0] + 1420);
    cast_1_output_array.data = AI_PTR(g_network_activations_map[0] + 1420);
    cast_1_output_array.data_start = AI_PTR(g_network_activations_map[0] + 1420);
    eltwise_3_output_array.data = AI_PTR(g_network_activations_map[0] + 1400);
    eltwise_3_output_array.data_start = AI_PTR(g_network_activations_map[0] + 1400);
    eltwise_2_output_array.data = AI_PTR(g_network_activations_map[0] + 1456);
    eltwise_2_output_array.data_start = AI_PTR(g_network_activations_map[0] + 1456);
    where_4_output_array.data = AI_PTR(g_network_activations_map[0] + 1464);
    where_4_output_array.data_start = AI_PTR(g_network_activations_map[0] + 1464);
    gather_5_output_array.data = AI_PTR(g_network_activations_map[0] + 1280);
    gather_5_output_array.data_start = AI_PTR(g_network_activations_map[0] + 1280);
    gemm_6_scratch0_array.data = AI_PTR(g_network_activations_map[0] + 1456);
    gemm_6_scratch0_array.data_start = AI_PTR(g_network_activations_map[0] + 1456);
    gemm_6_output_array.data = AI_PTR(g_network_activations_map[0] + 2224);
    gemm_6_output_array.data_start = AI_PTR(g_network_activations_map[0] + 2224);
    eltwise_8_output_array.data = AI_PTR(g_network_activations_map[0] + 2224);
    eltwise_8_output_array.data_start = AI_PTR(g_network_activations_map[0] + 2224);
    transpose_13_output_array.data = AI_PTR(g_network_activations_map[0] + 960);
    transpose_13_output_array.data_start = AI_PTR(g_network_activations_map[0] + 960);
    transpose_13_0_1_gemm_14_conversion_output_array.data = AI_PTR(g_network_activations_map[0] + 1456);
    transpose_13_0_1_gemm_14_conversion_output_array.data_start = AI_PTR(g_network_activations_map[0] + 1456);
    gemm_9_scratch0_array.data = AI_PTR(g_network_activations_map[0] + 512);
    gemm_9_scratch0_array.data_start = AI_PTR(g_network_activations_map[0] + 512);
    gemm_9_output_array.data = AI_PTR(g_network_activations_map[0] + 192);
    gemm_9_output_array.data_start = AI_PTR(g_network_activations_map[0] + 192);
    eltwise_11_output_array.data = AI_PTR(g_network_activations_map[0] + 512);
    eltwise_11_output_array.data_start = AI_PTR(g_network_activations_map[0] + 512);
    transpose_12_output_array.data = AI_PTR(g_network_activations_map[0] + 960);
    transpose_12_output_array.data_start = AI_PTR(g_network_activations_map[0] + 960);
    transpose_12_0_0_gemm_14_conversion_output_array.data = AI_PTR(g_network_activations_map[0] + 0);
    transpose_12_0_0_gemm_14_conversion_output_array.data_start = AI_PTR(g_network_activations_map[0] + 0);
    gemm_14_output_array.data = AI_PTR(g_network_activations_map[0] + 2736);
    gemm_14_output_array.data_start = AI_PTR(g_network_activations_map[0] + 2736);
    gemm_14_0_0_eltwise_15_conversion_output_array.data = AI_PTR(g_network_activations_map[0] + 0);
    gemm_14_0_0_eltwise_15_conversion_output_array.data_start = AI_PTR(g_network_activations_map[0] + 0);
    eltwise_15_output_array.data = AI_PTR(g_network_activations_map[0] + 52);
    eltwise_15_output_array.data_start = AI_PTR(g_network_activations_map[0] + 52);
    nl_17_scratch0_array.data = AI_PTR(g_network_activations_map[0] + 104);
    nl_17_scratch0_array.data_start = AI_PTR(g_network_activations_map[0] + 104);
    nl_17_output_array.data = AI_PTR(g_network_activations_map[0] + 0);
    nl_17_output_array.data_start = AI_PTR(g_network_activations_map[0] + 0);
    nl_17_0_0_gemm_22_conversion_output_array.data = AI_PTR(g_network_activations_map[0] + 1456);
    nl_17_0_0_gemm_22_conversion_output_array.data_start = AI_PTR(g_network_activations_map[0] + 1456);
    gemm_18_scratch0_array.data = AI_PTR(g_network_activations_map[0] + 0);
    gemm_18_scratch0_array.data_start = AI_PTR(g_network_activations_map[0] + 0);
    gemm_18_output_array.data = AI_PTR(g_network_activations_map[0] + 768);
    gemm_18_output_array.data_start = AI_PTR(g_network_activations_map[0] + 768);
    eltwise_20_output_array.data = AI_PTR(g_network_activations_map[0] + 0);
    eltwise_20_output_array.data_start = AI_PTR(g_network_activations_map[0] + 0);
    transpose_21_output_array.data = AI_PTR(g_network_activations_map[0] + 320);
    transpose_21_output_array.data_start = AI_PTR(g_network_activations_map[0] + 320);
    transpose_21_0_1_gemm_22_conversion_output_array.data = AI_PTR(g_network_activations_map[0] + 1656);
    transpose_21_0_1_gemm_22_conversion_output_array.data_start = AI_PTR(g_network_activations_map[0] + 1656);
    gemm_22_output_array.data = AI_PTR(g_network_activations_map[0] + 0);
    gemm_22_output_array.data_start = AI_PTR(g_network_activations_map[0] + 0);
    gemm_22_0_0_transpose_24_conversion_output_array.data = AI_PTR(g_network_activations_map[0] + 1456);
    gemm_22_0_0_transpose_24_conversion_output_array.data_start = AI_PTR(g_network_activations_map[0] + 1456);
    transpose_24_output_array.data = AI_PTR(g_network_activations_map[0] + 0);
    transpose_24_output_array.data_start = AI_PTR(g_network_activations_map[0] + 0);
    gemm_26_scratch0_array.data = AI_PTR(g_network_activations_map[0] + 320);
    gemm_26_scratch0_array.data_start = AI_PTR(g_network_activations_map[0] + 320);
    gemm_26_output_array.data = AI_PTR(g_network_activations_map[0] + 896);
    gemm_26_output_array.data_start = AI_PTR(g_network_activations_map[0] + 896);
    eltwise_27_output_array.data = AI_PTR(g_network_activations_map[0] + 0);
    eltwise_27_output_array.data_start = AI_PTR(g_network_activations_map[0] + 0);
    eltwise_27_0_0_reduce_28_conversion_output_array.data = AI_PTR(g_network_activations_map[0] + 160);
    eltwise_27_0_0_reduce_28_conversion_output_array.data_start = AI_PTR(g_network_activations_map[0] + 160);
    reduce_28_output_array.data = AI_PTR(g_network_activations_map[0] + 800);
    reduce_28_output_array.data_start = AI_PTR(g_network_activations_map[0] + 800);
    reduce_28_Mul_output_array.data = AI_PTR(g_network_activations_map[0] + 820);
    reduce_28_Mul_output_array.data_start = AI_PTR(g_network_activations_map[0] + 820);
    reduce_28_Mul_0_0_conversion_29_conversion_output_array.data = AI_PTR(g_network_activations_map[0] + 800);
    reduce_28_Mul_0_0_conversion_29_conversion_output_array.data_start = AI_PTR(g_network_activations_map[0] + 800);
    reduce_28_Mul_0_0_conversion_29_conversion_0_1_eltwise_32_conversion_output_array.data = AI_PTR(g_network_activations_map[0] + 808);
    reduce_28_Mul_0_0_conversion_29_conversion_0_1_eltwise_32_conversion_output_array.data_start = AI_PTR(g_network_activations_map[0] + 808);
    eltwise_32_output_array.data = AI_PTR(g_network_activations_map[0] + 1456);
    eltwise_32_output_array.data_start = AI_PTR(g_network_activations_map[0] + 1456);
    reduce_33_output_array.data = AI_PTR(g_network_activations_map[0] + 160);
    reduce_33_output_array.data_start = AI_PTR(g_network_activations_map[0] + 160);
    reduce_33_Mul_output_array.data = AI_PTR(g_network_activations_map[0] + 180);
    reduce_33_Mul_output_array.data_start = AI_PTR(g_network_activations_map[0] + 180);
    reduce_33_Mul_0_0_eltwise_34_conversion_output_array.data = AI_PTR(g_network_activations_map[0] + 160);
    reduce_33_Mul_0_0_eltwise_34_conversion_output_array.data_start = AI_PTR(g_network_activations_map[0] + 160);
    eltwise_34_output_array.data = AI_PTR(g_network_activations_map[0] + 168);
    eltwise_34_output_array.data_start = AI_PTR(g_network_activations_map[0] + 168);
    nl_35_output_array.data = AI_PTR(g_network_activations_map[0] + 160);
    nl_35_output_array.data_start = AI_PTR(g_network_activations_map[0] + 160);
    eltwise_36_output_array.data = AI_PTR(g_network_activations_map[0] + 168);
    eltwise_36_output_array.data_start = AI_PTR(g_network_activations_map[0] + 168);
    eltwise_39_output_array.data = AI_PTR(g_network_activations_map[0] + 328);
    eltwise_39_output_array.data_start = AI_PTR(g_network_activations_map[0] + 328);
    conversion_29_output_array.data = AI_PTR(g_network_activations_map[0] + 0);
    conversion_29_output_array.data_start = AI_PTR(g_network_activations_map[0] + 0);
    nl_30_output_array.data = AI_PTR(g_network_activations_map[0] + 20);
    nl_30_output_array.data_start = AI_PTR(g_network_activations_map[0] + 20);
    conversion_31_output_array.data = AI_PTR(g_network_activations_map[0] + 0);
    conversion_31_output_array.data_start = AI_PTR(g_network_activations_map[0] + 0);
    eltwise_37_output_array.data = AI_PTR(g_network_activations_map[0] + 8);
    eltwise_37_output_array.data_start = AI_PTR(g_network_activations_map[0] + 8);
    eltwise_38_output_array.data = AI_PTR(g_network_activations_map[0] + 168);
    eltwise_38_output_array.data_start = AI_PTR(g_network_activations_map[0] + 168);
    eltwise_40_output_array.data = AI_PTR(g_network_activations_map[0] + 0);
    eltwise_40_output_array.data_start = AI_PTR(g_network_activations_map[0] + 0);
    gemm_41_scratch0_array.data = AI_PTR(g_network_activations_map[0] + 160);
    gemm_41_scratch0_array.data_start = AI_PTR(g_network_activations_map[0] + 160);
    gemm_41_output_array.data = AI_PTR(g_network_activations_map[0] + 928);
    gemm_41_output_array.data_start = AI_PTR(g_network_activations_map[0] + 928);
    gemm_42_scratch0_array.data = AI_PTR(g_network_activations_map[0] + 160);
    gemm_42_scratch0_array.data_start = AI_PTR(g_network_activations_map[0] + 160);
    gemm_42_output_array.data = AI_PTR(g_network_activations_map[0] + 736);
    gemm_42_output_array.data_start = AI_PTR(g_network_activations_map[0] + 736);
    eltwise_43_output_array.data = AI_PTR(g_network_activations_map[0] + 160);
    eltwise_43_output_array.data_start = AI_PTR(g_network_activations_map[0] + 160);
    eltwise_43_0_0_reduce_44_conversion_output_array.data = AI_PTR(g_network_activations_map[0] + 320);
    eltwise_43_0_0_reduce_44_conversion_output_array.data_start = AI_PTR(g_network_activations_map[0] + 320);
    reduce_44_output_array.data = AI_PTR(g_network_activations_map[0] + 0);
    reduce_44_output_array.data_start = AI_PTR(g_network_activations_map[0] + 0);
    reduce_44_Mul_output_array.data = AI_PTR(g_network_activations_map[0] + 20);
    reduce_44_Mul_output_array.data_start = AI_PTR(g_network_activations_map[0] + 20);
    reduce_44_Mul_0_0_conversion_45_conversion_output_array.data = AI_PTR(g_network_activations_map[0] + 0);
    reduce_44_Mul_0_0_conversion_45_conversion_output_array.data_start = AI_PTR(g_network_activations_map[0] + 0);
    reduce_44_Mul_0_0_conversion_45_conversion_0_1_eltwise_48_conversion_output_array.data = AI_PTR(g_network_activations_map[0] + 8);
    reduce_44_Mul_0_0_conversion_45_conversion_0_1_eltwise_48_conversion_output_array.data_start = AI_PTR(g_network_activations_map[0] + 8);
    eltwise_48_output_array.data = AI_PTR(g_network_activations_map[0] + 1456);
    eltwise_48_output_array.data_start = AI_PTR(g_network_activations_map[0] + 1456);
    reduce_49_output_array.data = AI_PTR(g_network_activations_map[0] + 8);
    reduce_49_output_array.data_start = AI_PTR(g_network_activations_map[0] + 8);
    reduce_49_Mul_output_array.data = AI_PTR(g_network_activations_map[0] + 28);
    reduce_49_Mul_output_array.data_start = AI_PTR(g_network_activations_map[0] + 28);
    reduce_49_Mul_0_0_eltwise_50_conversion_output_array.data = AI_PTR(g_network_activations_map[0] + 8);
    reduce_49_Mul_0_0_eltwise_50_conversion_output_array.data_start = AI_PTR(g_network_activations_map[0] + 8);
    eltwise_50_output_array.data = AI_PTR(g_network_activations_map[0] + 16);
    eltwise_50_output_array.data_start = AI_PTR(g_network_activations_map[0] + 16);
    nl_51_output_array.data = AI_PTR(g_network_activations_map[0] + 8);
    nl_51_output_array.data_start = AI_PTR(g_network_activations_map[0] + 8);
    eltwise_52_output_array.data = AI_PTR(g_network_activations_map[0] + 320);
    eltwise_52_output_array.data_start = AI_PTR(g_network_activations_map[0] + 320);
    eltwise_55_output_array.data = AI_PTR(g_network_activations_map[0] + 480);
    eltwise_55_output_array.data_start = AI_PTR(g_network_activations_map[0] + 480);
    conversion_45_output_array.data = AI_PTR(g_network_activations_map[0] + 8);
    conversion_45_output_array.data_start = AI_PTR(g_network_activations_map[0] + 8);
    nl_46_output_array.data = AI_PTR(g_network_activations_map[0] + 28);
    nl_46_output_array.data_start = AI_PTR(g_network_activations_map[0] + 28);
    conversion_47_output_array.data = AI_PTR(g_network_activations_map[0] + 0);
    conversion_47_output_array.data_start = AI_PTR(g_network_activations_map[0] + 0);
    eltwise_53_output_array.data = AI_PTR(g_network_activations_map[0] + 8);
    eltwise_53_output_array.data_start = AI_PTR(g_network_activations_map[0] + 8);
    eltwise_54_output_array.data = AI_PTR(g_network_activations_map[0] + 168);
    eltwise_54_output_array.data_start = AI_PTR(g_network_activations_map[0] + 168);
    eltwise_56_output_array.data = AI_PTR(g_network_activations_map[0] + 0);
    eltwise_56_output_array.data_start = AI_PTR(g_network_activations_map[0] + 0);
    gemm_57_scratch0_array.data = AI_PTR(g_network_activations_map[0] + 160);
    gemm_57_scratch0_array.data_start = AI_PTR(g_network_activations_map[0] + 160);
    gemm_57_output_array.data = AI_PTR(g_network_activations_map[0] + 928);
    gemm_57_output_array.data_start = AI_PTR(g_network_activations_map[0] + 928);
    eltwise_59_output_array.data = AI_PTR(g_network_activations_map[0] + 160);
    eltwise_59_output_array.data_start = AI_PTR(g_network_activations_map[0] + 160);
    transpose_64_output_array.data = AI_PTR(g_network_activations_map[0] + 480);
    transpose_64_output_array.data_start = AI_PTR(g_network_activations_map[0] + 480);
    transpose_64_0_1_gemm_65_conversion_output_array.data = AI_PTR(g_network_activations_map[0] + 1456);
    transpose_64_0_1_gemm_65_conversion_output_array.data_start = AI_PTR(g_network_activations_map[0] + 1456);
    gemm_60_scratch0_array.data = AI_PTR(g_network_activations_map[0] + 160);
    gemm_60_scratch0_array.data_start = AI_PTR(g_network_activations_map[0] + 160);
    gemm_60_output_array.data = AI_PTR(g_network_activations_map[0] + 928);
    gemm_60_output_array.data_start = AI_PTR(g_network_activations_map[0] + 928);
    eltwise_62_output_array.data = AI_PTR(g_network_activations_map[0] + 160);
    eltwise_62_output_array.data_start = AI_PTR(g_network_activations_map[0] + 160);
    transpose_63_output_array.data = AI_PTR(g_network_activations_map[0] + 1128);
    transpose_63_output_array.data_start = AI_PTR(g_network_activations_map[0] + 1128);
    transpose_63_0_0_gemm_65_conversion_output_array.data = AI_PTR(g_network_activations_map[0] + 168);
    transpose_63_0_0_gemm_65_conversion_output_array.data_start = AI_PTR(g_network_activations_map[0] + 168);
    gemm_65_output_array.data = AI_PTR(g_network_activations_map[0] + 2736);
    gemm_65_output_array.data_start = AI_PTR(g_network_activations_map[0] + 2736);
    gemm_65_0_0_eltwise_66_conversion_output_array.data = AI_PTR(g_network_activations_map[0] + 160);
    gemm_65_0_0_eltwise_66_conversion_output_array.data_start = AI_PTR(g_network_activations_map[0] + 160);
    eltwise_66_output_array.data = AI_PTR(g_network_activations_map[0] + 212);
    eltwise_66_output_array.data_start = AI_PTR(g_network_activations_map[0] + 212);
    nl_68_scratch0_array.data = AI_PTR(g_network_activations_map[0] + 264);
    nl_68_scratch0_array.data_start = AI_PTR(g_network_activations_map[0] + 264);
    nl_68_output_array.data = AI_PTR(g_network_activations_map[0] + 160);
    nl_68_output_array.data_start = AI_PTR(g_network_activations_map[0] + 160);
    nl_68_0_0_gemm_73_conversion_output_array.data = AI_PTR(g_network_activations_map[0] + 1456);
    nl_68_0_0_gemm_73_conversion_output_array.data_start = AI_PTR(g_network_activations_map[0] + 1456);
    gemm_69_scratch0_array.data = AI_PTR(g_network_activations_map[0] + 160);
    gemm_69_scratch0_array.data_start = AI_PTR(g_network_activations_map[0] + 160);
    gemm_69_output_array.data = AI_PTR(g_network_activations_map[0] + 928);
    gemm_69_output_array.data_start = AI_PTR(g_network_activations_map[0] + 928);
    eltwise_71_output_array.data = AI_PTR(g_network_activations_map[0] + 160);
    eltwise_71_output_array.data_start = AI_PTR(g_network_activations_map[0] + 160);
    transpose_72_output_array.data = AI_PTR(g_network_activations_map[0] + 480);
    transpose_72_output_array.data_start = AI_PTR(g_network_activations_map[0] + 480);
    transpose_72_0_1_gemm_73_conversion_output_array.data = AI_PTR(g_network_activations_map[0] + 1656);
    transpose_72_0_1_gemm_73_conversion_output_array.data_start = AI_PTR(g_network_activations_map[0] + 1656);
    gemm_73_output_array.data = AI_PTR(g_network_activations_map[0] + 160);
    gemm_73_output_array.data_start = AI_PTR(g_network_activations_map[0] + 160);
    gemm_73_0_0_transpose_75_conversion_output_array.data = AI_PTR(g_network_activations_map[0] + 1440);
    gemm_73_0_0_transpose_75_conversion_output_array.data_start = AI_PTR(g_network_activations_map[0] + 1440);
    transpose_75_output_array.data = AI_PTR(g_network_activations_map[0] + 160);
    transpose_75_output_array.data_start = AI_PTR(g_network_activations_map[0] + 160);
    gemm_77_scratch0_array.data = AI_PTR(g_network_activations_map[0] + 480);
    gemm_77_scratch0_array.data_start = AI_PTR(g_network_activations_map[0] + 480);
    gemm_77_output_array.data = AI_PTR(g_network_activations_map[0] + 1056);
    gemm_77_output_array.data_start = AI_PTR(g_network_activations_map[0] + 1056);
    eltwise_78_output_array.data = AI_PTR(g_network_activations_map[0] + 160);
    eltwise_78_output_array.data_start = AI_PTR(g_network_activations_map[0] + 160);
    eltwise_78_0_0_reduce_79_conversion_output_array.data = AI_PTR(g_network_activations_map[0] + 320);
    eltwise_78_0_0_reduce_79_conversion_output_array.data_start = AI_PTR(g_network_activations_map[0] + 320);
    reduce_79_output_array.data = AI_PTR(g_network_activations_map[0] + 0);
    reduce_79_output_array.data_start = AI_PTR(g_network_activations_map[0] + 0);
    reduce_79_Mul_output_array.data = AI_PTR(g_network_activations_map[0] + 20);
    reduce_79_Mul_output_array.data_start = AI_PTR(g_network_activations_map[0] + 20);
    reduce_79_Mul_0_0_conversion_80_conversion_output_array.data = AI_PTR(g_network_activations_map[0] + 0);
    reduce_79_Mul_0_0_conversion_80_conversion_output_array.data_start = AI_PTR(g_network_activations_map[0] + 0);
    reduce_79_Mul_0_0_conversion_80_conversion_0_1_eltwise_83_conversion_output_array.data = AI_PTR(g_network_activations_map[0] + 8);
    reduce_79_Mul_0_0_conversion_80_conversion_0_1_eltwise_83_conversion_output_array.data_start = AI_PTR(g_network_activations_map[0] + 8);
    eltwise_83_output_array.data = AI_PTR(g_network_activations_map[0] + 960);
    eltwise_83_output_array.data_start = AI_PTR(g_network_activations_map[0] + 960);
    reduce_84_output_array.data = AI_PTR(g_network_activations_map[0] + 8);
    reduce_84_output_array.data_start = AI_PTR(g_network_activations_map[0] + 8);
    reduce_84_Mul_output_array.data = AI_PTR(g_network_activations_map[0] + 28);
    reduce_84_Mul_output_array.data_start = AI_PTR(g_network_activations_map[0] + 28);
    reduce_84_Mul_0_0_eltwise_85_conversion_output_array.data = AI_PTR(g_network_activations_map[0] + 8);
    reduce_84_Mul_0_0_eltwise_85_conversion_output_array.data_start = AI_PTR(g_network_activations_map[0] + 8);
    eltwise_85_output_array.data = AI_PTR(g_network_activations_map[0] + 16);
    eltwise_85_output_array.data_start = AI_PTR(g_network_activations_map[0] + 16);
    nl_86_output_array.data = AI_PTR(g_network_activations_map[0] + 8);
    nl_86_output_array.data_start = AI_PTR(g_network_activations_map[0] + 8);
    eltwise_87_output_array.data = AI_PTR(g_network_activations_map[0] + 320);
    eltwise_87_output_array.data_start = AI_PTR(g_network_activations_map[0] + 320);
    eltwise_90_output_array.data = AI_PTR(g_network_activations_map[0] + 480);
    eltwise_90_output_array.data_start = AI_PTR(g_network_activations_map[0] + 480);
    conversion_80_output_array.data = AI_PTR(g_network_activations_map[0] + 8);
    conversion_80_output_array.data_start = AI_PTR(g_network_activations_map[0] + 8);
    nl_81_output_array.data = AI_PTR(g_network_activations_map[0] + 28);
    nl_81_output_array.data_start = AI_PTR(g_network_activations_map[0] + 28);
    conversion_82_output_array.data = AI_PTR(g_network_activations_map[0] + 0);
    conversion_82_output_array.data_start = AI_PTR(g_network_activations_map[0] + 0);
    eltwise_88_output_array.data = AI_PTR(g_network_activations_map[0] + 8);
    eltwise_88_output_array.data_start = AI_PTR(g_network_activations_map[0] + 8);
    eltwise_89_output_array.data = AI_PTR(g_network_activations_map[0] + 168);
    eltwise_89_output_array.data_start = AI_PTR(g_network_activations_map[0] + 168);
    eltwise_91_output_array.data = AI_PTR(g_network_activations_map[0] + 0);
    eltwise_91_output_array.data_start = AI_PTR(g_network_activations_map[0] + 0);
    gemm_92_scratch0_array.data = AI_PTR(g_network_activations_map[0] + 160);
    gemm_92_scratch0_array.data_start = AI_PTR(g_network_activations_map[0] + 160);
    gemm_92_output_array.data = AI_PTR(g_network_activations_map[0] + 928);
    gemm_92_output_array.data_start = AI_PTR(g_network_activations_map[0] + 928);
    gemm_93_scratch0_array.data = AI_PTR(g_network_activations_map[0] + 160);
    gemm_93_scratch0_array.data_start = AI_PTR(g_network_activations_map[0] + 160);
    gemm_93_output_array.data = AI_PTR(g_network_activations_map[0] + 736);
    gemm_93_output_array.data_start = AI_PTR(g_network_activations_map[0] + 736);
    eltwise_94_output_array.data = AI_PTR(g_network_activations_map[0] + 160);
    eltwise_94_output_array.data_start = AI_PTR(g_network_activations_map[0] + 160);
    eltwise_94_0_0_reduce_95_conversion_output_array.data = AI_PTR(g_network_activations_map[0] + 320);
    eltwise_94_0_0_reduce_95_conversion_output_array.data_start = AI_PTR(g_network_activations_map[0] + 320);
    reduce_95_output_array.data = AI_PTR(g_network_activations_map[0] + 0);
    reduce_95_output_array.data_start = AI_PTR(g_network_activations_map[0] + 0);
    reduce_95_Mul_output_array.data = AI_PTR(g_network_activations_map[0] + 20);
    reduce_95_Mul_output_array.data_start = AI_PTR(g_network_activations_map[0] + 20);
    reduce_95_Mul_0_0_conversion_96_conversion_output_array.data = AI_PTR(g_network_activations_map[0] + 0);
    reduce_95_Mul_0_0_conversion_96_conversion_output_array.data_start = AI_PTR(g_network_activations_map[0] + 0);
    reduce_95_Mul_0_0_conversion_96_conversion_0_1_eltwise_99_conversion_output_array.data = AI_PTR(g_network_activations_map[0] + 8);
    reduce_95_Mul_0_0_conversion_96_conversion_0_1_eltwise_99_conversion_output_array.data_start = AI_PTR(g_network_activations_map[0] + 8);
    eltwise_99_output_array.data = AI_PTR(g_network_activations_map[0] + 960);
    eltwise_99_output_array.data_start = AI_PTR(g_network_activations_map[0] + 960);
    reduce_100_output_array.data = AI_PTR(g_network_activations_map[0] + 8);
    reduce_100_output_array.data_start = AI_PTR(g_network_activations_map[0] + 8);
    reduce_100_Mul_output_array.data = AI_PTR(g_network_activations_map[0] + 28);
    reduce_100_Mul_output_array.data_start = AI_PTR(g_network_activations_map[0] + 28);
    reduce_100_Mul_0_0_eltwise_101_conversion_output_array.data = AI_PTR(g_network_activations_map[0] + 8);
    reduce_100_Mul_0_0_eltwise_101_conversion_output_array.data_start = AI_PTR(g_network_activations_map[0] + 8);
    eltwise_101_output_array.data = AI_PTR(g_network_activations_map[0] + 16);
    eltwise_101_output_array.data_start = AI_PTR(g_network_activations_map[0] + 16);
    nl_102_output_array.data = AI_PTR(g_network_activations_map[0] + 8);
    nl_102_output_array.data_start = AI_PTR(g_network_activations_map[0] + 8);
    eltwise_103_output_array.data = AI_PTR(g_network_activations_map[0] + 320);
    eltwise_103_output_array.data_start = AI_PTR(g_network_activations_map[0] + 320);
    eltwise_106_output_array.data = AI_PTR(g_network_activations_map[0] + 480);
    eltwise_106_output_array.data_start = AI_PTR(g_network_activations_map[0] + 480);
    conversion_96_output_array.data = AI_PTR(g_network_activations_map[0] + 8);
    conversion_96_output_array.data_start = AI_PTR(g_network_activations_map[0] + 8);
    nl_97_output_array.data = AI_PTR(g_network_activations_map[0] + 28);
    nl_97_output_array.data_start = AI_PTR(g_network_activations_map[0] + 28);
    conversion_98_output_array.data = AI_PTR(g_network_activations_map[0] + 0);
    conversion_98_output_array.data_start = AI_PTR(g_network_activations_map[0] + 0);
    eltwise_104_output_array.data = AI_PTR(g_network_activations_map[0] + 8);
    eltwise_104_output_array.data_start = AI_PTR(g_network_activations_map[0] + 8);
    eltwise_105_output_array.data = AI_PTR(g_network_activations_map[0] + 168);
    eltwise_105_output_array.data_start = AI_PTR(g_network_activations_map[0] + 168);
    eltwise_107_output_array.data = AI_PTR(g_network_activations_map[0] + 0);
    eltwise_107_output_array.data_start = AI_PTR(g_network_activations_map[0] + 0);
    slice_108_gather_0_output_array.data = AI_PTR(g_network_activations_map[0] + 160);
    slice_108_gather_0_output_array.data_start = AI_PTR(g_network_activations_map[0] + 160);
    gemm_109_scratch0_array.data = AI_PTR(g_network_activations_map[0] + 192);
    gemm_109_scratch0_array.data_start = AI_PTR(g_network_activations_map[0] + 192);
    gemm_109_output_array.data = AI_PTR(g_network_activations_map[0] + 0);
    gemm_109_output_array.data_start = AI_PTR(g_network_activations_map[0] + 0);
    nl_110_scratch0_array.data = AI_PTR(g_network_activations_map[0] + 100);
    nl_110_scratch0_array.data_start = AI_PTR(g_network_activations_map[0] + 100);
    nl_110_output_array.data = AI_PTR(g_network_activations_map[0] + 1124);
    nl_110_output_array.data_start = AI_PTR(g_network_activations_map[0] + 1124);
    return true;
  }
  AI_ERROR_TRAP(net_ctx, INIT_FAILED, NETWORK_ACTIVATIONS);
  return false;
}




/******************************************************************************/
AI_DECLARE_STATIC
ai_bool network_configure_weights(
  ai_network* net_ctx, const ai_network_params* params)
{
  AI_ASSERT(net_ctx)

  if (ai_platform_get_weights_map(g_network_weights_map, 1, params)) {
    /* Updating weights (byte) offsets */
    
    gemm_73_bias_array.format |= AI_FMT_FLAG_CONST;
    gemm_73_bias_array.data = AI_PTR(g_network_weights_map[0] + 0);
    gemm_73_bias_array.data_start = AI_PTR(g_network_weights_map[0] + 0);
    gemm_65_bias_array.format |= AI_FMT_FLAG_CONST;
    gemm_65_bias_array.data = AI_PTR(g_network_weights_map[0] + 4);
    gemm_65_bias_array.data_start = AI_PTR(g_network_weights_map[0] + 4);
    gemm_22_bias_array.format |= AI_FMT_FLAG_CONST;
    gemm_22_bias_array.data = AI_PTR(g_network_weights_map[0] + 8);
    gemm_22_bias_array.data_start = AI_PTR(g_network_weights_map[0] + 8);
    gemm_14_bias_array.format |= AI_FMT_FLAG_CONST;
    gemm_14_bias_array.data = AI_PTR(g_network_weights_map[0] + 12);
    gemm_14_bias_array.data_start = AI_PTR(g_network_weights_map[0] + 12);
    slice_108_gather_0_placeholder_array.format |= AI_FMT_FLAG_CONST;
    slice_108_gather_0_placeholder_array.data = AI_PTR(g_network_weights_map[0] + 16);
    slice_108_gather_0_placeholder_array.data_start = AI_PTR(g_network_weights_map[0] + 16);
    tfl_pseudo_qconst2_array.format |= AI_FMT_FLAG_CONST;
    tfl_pseudo_qconst2_array.data = AI_PTR(g_network_weights_map[0] + 20);
    tfl_pseudo_qconst2_array.data_start = AI_PTR(g_network_weights_map[0] + 20);
    tfl_pseudo_qconst3_array.format |= AI_FMT_FLAG_CONST;
    tfl_pseudo_qconst3_array.data = AI_PTR(g_network_weights_map[0] + 52);
    tfl_pseudo_qconst3_array.data_start = AI_PTR(g_network_weights_map[0] + 52);
    tfl_pseudo_qconst8_array.format |= AI_FMT_FLAG_CONST;
    tfl_pseudo_qconst8_array.data = AI_PTR(g_network_weights_map[0] + 84);
    tfl_pseudo_qconst8_array.data_start = AI_PTR(g_network_weights_map[0] + 84);
    tfl_pseudo_qconst9_array.format |= AI_FMT_FLAG_CONST;
    tfl_pseudo_qconst9_array.data = AI_PTR(g_network_weights_map[0] + 116);
    tfl_pseudo_qconst9_array.data_start = AI_PTR(g_network_weights_map[0] + 116);
    tfl_pseudo_qconst12_array.format |= AI_FMT_FLAG_CONST;
    tfl_pseudo_qconst12_array.data = AI_PTR(g_network_weights_map[0] + 148);
    tfl_pseudo_qconst12_array.data_start = AI_PTR(g_network_weights_map[0] + 148);
    tfl_pseudo_qconst14_array.format |= AI_FMT_FLAG_CONST;
    tfl_pseudo_qconst14_array.data = AI_PTR(g_network_weights_map[0] + 212);
    tfl_pseudo_qconst14_array.data_start = AI_PTR(g_network_weights_map[0] + 212);
    tfl_pseudo_qconst16_array.format |= AI_FMT_FLAG_CONST;
    tfl_pseudo_qconst16_array.data = AI_PTR(g_network_weights_map[0] + 276);
    tfl_pseudo_qconst16_array.data_start = AI_PTR(g_network_weights_map[0] + 276);
    tfl_pseudo_qconst18_array.format |= AI_FMT_FLAG_CONST;
    tfl_pseudo_qconst18_array.data = AI_PTR(g_network_weights_map[0] + 340);
    tfl_pseudo_qconst18_array.data_start = AI_PTR(g_network_weights_map[0] + 340);
    tfl_pseudo_qconst19_array.format |= AI_FMT_FLAG_CONST;
    tfl_pseudo_qconst19_array.data = AI_PTR(g_network_weights_map[0] + 372);
    tfl_pseudo_qconst19_array.data_start = AI_PTR(g_network_weights_map[0] + 372);
    tfl_pseudo_qconst24_array.format |= AI_FMT_FLAG_CONST;
    tfl_pseudo_qconst24_array.data = AI_PTR(g_network_weights_map[0] + 404);
    tfl_pseudo_qconst24_array.data_start = AI_PTR(g_network_weights_map[0] + 404);
    tfl_pseudo_qconst25_array.format |= AI_FMT_FLAG_CONST;
    tfl_pseudo_qconst25_array.data = AI_PTR(g_network_weights_map[0] + 436);
    tfl_pseudo_qconst25_array.data_start = AI_PTR(g_network_weights_map[0] + 436);
    tfl_pseudo_qconst26_array.format |= AI_FMT_FLAG_CONST;
    tfl_pseudo_qconst26_array.data = AI_PTR(g_network_weights_map[0] + 468);
    tfl_pseudo_qconst26_array.data_start = AI_PTR(g_network_weights_map[0] + 468);
    tfl_pseudo_qconst29_array.format |= AI_FMT_FLAG_CONST;
    tfl_pseudo_qconst29_array.data = AI_PTR(g_network_weights_map[0] + 472);
    tfl_pseudo_qconst29_array.data_start = AI_PTR(g_network_weights_map[0] + 472);
    tfl_pseudo_qconst31_array.format |= AI_FMT_FLAG_CONST;
    tfl_pseudo_qconst31_array.data = AI_PTR(g_network_weights_map[0] + 536);
    tfl_pseudo_qconst31_array.data_start = AI_PTR(g_network_weights_map[0] + 536);
    tfl_pseudo_qconst32_array.format |= AI_FMT_FLAG_CONST;
    tfl_pseudo_qconst32_array.data = AI_PTR(g_network_weights_map[0] + 540);
    tfl_pseudo_qconst32_array.data_start = AI_PTR(g_network_weights_map[0] + 540);
    tfl_pseudo_qconst34_array.format |= AI_FMT_FLAG_CONST;
    tfl_pseudo_qconst34_array.data = AI_PTR(g_network_weights_map[0] + 604);
    tfl_pseudo_qconst34_array.data_start = AI_PTR(g_network_weights_map[0] + 604);
    tfl_pseudo_qconst36_array.format |= AI_FMT_FLAG_CONST;
    tfl_pseudo_qconst36_array.data = AI_PTR(g_network_weights_map[0] + 668);
    tfl_pseudo_qconst36_array.data_start = AI_PTR(g_network_weights_map[0] + 668);
    arith_constant1_array.format |= AI_FMT_FLAG_CONST;
    arith_constant1_array.data = AI_PTR(g_network_weights_map[0] + 3868);
    arith_constant1_array.data_start = AI_PTR(g_network_weights_map[0] + 3868);
    arith_constant_array.format |= AI_FMT_FLAG_CONST;
    arith_constant_array.data = AI_PTR(g_network_weights_map[0] + 3872);
    arith_constant_array.data_start = AI_PTR(g_network_weights_map[0] + 3872);
    gemm_6_weights_array.format |= AI_FMT_FLAG_CONST;
    gemm_6_weights_array.data = AI_PTR(g_network_weights_map[0] + 3876);
    gemm_6_weights_array.data_start = AI_PTR(g_network_weights_map[0] + 3876);
    gemm_6_bias_array.format |= AI_FMT_FLAG_CONST;
    gemm_6_bias_array.data = AI_PTR(g_network_weights_map[0] + 5924);
    gemm_6_bias_array.data_start = AI_PTR(g_network_weights_map[0] + 5924);
    gemm_9_weights_array.format |= AI_FMT_FLAG_CONST;
    gemm_9_weights_array.data = AI_PTR(g_network_weights_map[0] + 6180);
    gemm_9_weights_array.data_start = AI_PTR(g_network_weights_map[0] + 6180);
    gemm_18_weights_array.format |= AI_FMT_FLAG_CONST;
    gemm_18_weights_array.data = AI_PTR(g_network_weights_map[0] + 8228);
    gemm_18_weights_array.data_start = AI_PTR(g_network_weights_map[0] + 8228);
    gemm_26_weights_array.format |= AI_FMT_FLAG_CONST;
    gemm_26_weights_array.data = AI_PTR(g_network_weights_map[0] + 10276);
    gemm_26_weights_array.data_start = AI_PTR(g_network_weights_map[0] + 10276);
    gemm_26_bias_array.format |= AI_FMT_FLAG_CONST;
    gemm_26_bias_array.data = AI_PTR(g_network_weights_map[0] + 12324);
    gemm_26_bias_array.data_start = AI_PTR(g_network_weights_map[0] + 12324);
    reduce_28_Mul_scale_array.format |= AI_FMT_FLAG_CONST;
    reduce_28_Mul_scale_array.data = AI_PTR(g_network_weights_map[0] + 12452);
    reduce_28_Mul_scale_array.data_start = AI_PTR(g_network_weights_map[0] + 12452);
    reduce_28_Mul_bias_array.format |= AI_FMT_FLAG_CONST;
    reduce_28_Mul_bias_array.data = AI_PTR(g_network_weights_map[0] + 12456);
    reduce_28_Mul_bias_array.data_start = AI_PTR(g_network_weights_map[0] + 12456);
    gemm_41_weights_array.format |= AI_FMT_FLAG_CONST;
    gemm_41_weights_array.data = AI_PTR(g_network_weights_map[0] + 12460);
    gemm_41_weights_array.data_start = AI_PTR(g_network_weights_map[0] + 12460);
    gemm_41_bias_array.format |= AI_FMT_FLAG_CONST;
    gemm_41_bias_array.data = AI_PTR(g_network_weights_map[0] + 14508);
    gemm_41_bias_array.data_start = AI_PTR(g_network_weights_map[0] + 14508);
    gemm_42_weights_array.format |= AI_FMT_FLAG_CONST;
    gemm_42_weights_array.data = AI_PTR(g_network_weights_map[0] + 14764);
    gemm_42_weights_array.data_start = AI_PTR(g_network_weights_map[0] + 14764);
    gemm_42_bias_array.format |= AI_FMT_FLAG_CONST;
    gemm_42_bias_array.data = AI_PTR(g_network_weights_map[0] + 16812);
    gemm_42_bias_array.data_start = AI_PTR(g_network_weights_map[0] + 16812);
    gemm_57_weights_array.format |= AI_FMT_FLAG_CONST;
    gemm_57_weights_array.data = AI_PTR(g_network_weights_map[0] + 16940);
    gemm_57_weights_array.data_start = AI_PTR(g_network_weights_map[0] + 16940);
    gemm_60_weights_array.format |= AI_FMT_FLAG_CONST;
    gemm_60_weights_array.data = AI_PTR(g_network_weights_map[0] + 18988);
    gemm_60_weights_array.data_start = AI_PTR(g_network_weights_map[0] + 18988);
    gemm_69_weights_array.format |= AI_FMT_FLAG_CONST;
    gemm_69_weights_array.data = AI_PTR(g_network_weights_map[0] + 21036);
    gemm_69_weights_array.data_start = AI_PTR(g_network_weights_map[0] + 21036);
    gemm_77_weights_array.format |= AI_FMT_FLAG_CONST;
    gemm_77_weights_array.data = AI_PTR(g_network_weights_map[0] + 23084);
    gemm_77_weights_array.data_start = AI_PTR(g_network_weights_map[0] + 23084);
    gemm_77_bias_array.format |= AI_FMT_FLAG_CONST;
    gemm_77_bias_array.data = AI_PTR(g_network_weights_map[0] + 25132);
    gemm_77_bias_array.data_start = AI_PTR(g_network_weights_map[0] + 25132);
    gemm_92_weights_array.format |= AI_FMT_FLAG_CONST;
    gemm_92_weights_array.data = AI_PTR(g_network_weights_map[0] + 25260);
    gemm_92_weights_array.data_start = AI_PTR(g_network_weights_map[0] + 25260);
    gemm_92_bias_array.format |= AI_FMT_FLAG_CONST;
    gemm_92_bias_array.data = AI_PTR(g_network_weights_map[0] + 27308);
    gemm_92_bias_array.data_start = AI_PTR(g_network_weights_map[0] + 27308);
    gemm_93_weights_array.format |= AI_FMT_FLAG_CONST;
    gemm_93_weights_array.data = AI_PTR(g_network_weights_map[0] + 27564);
    gemm_93_weights_array.data_start = AI_PTR(g_network_weights_map[0] + 27564);
    gemm_93_bias_array.format |= AI_FMT_FLAG_CONST;
    gemm_93_bias_array.data = AI_PTR(g_network_weights_map[0] + 29612);
    gemm_93_bias_array.data_start = AI_PTR(g_network_weights_map[0] + 29612);
    gemm_109_weights_array.format |= AI_FMT_FLAG_CONST;
    gemm_109_weights_array.data = AI_PTR(g_network_weights_map[0] + 29740);
    gemm_109_weights_array.data_start = AI_PTR(g_network_weights_map[0] + 29740);
    gemm_109_bias_array.format |= AI_FMT_FLAG_CONST;
    gemm_109_bias_array.data = AI_PTR(g_network_weights_map[0] + 32940);
    gemm_109_bias_array.data_start = AI_PTR(g_network_weights_map[0] + 32940);
    return true;
  }
  AI_ERROR_TRAP(net_ctx, INIT_FAILED, NETWORK_WEIGHTS);
  return false;
}


/**  PUBLIC APIs SECTION  *****************************************************/



AI_DEPRECATED
AI_API_ENTRY
ai_bool ai_network_get_info(
  ai_handle network, ai_network_report* report)
{
  ai_network* net_ctx = AI_NETWORK_ACQUIRE_CTX(network);

  if (report && net_ctx)
  {
    ai_network_report r = {
      .model_name        = AI_NETWORK_MODEL_NAME,
      .model_signature   = AI_NETWORK_MODEL_SIGNATURE,
      .model_datetime    = AI_TOOLS_DATE_TIME,
      
      .compile_datetime  = AI_TOOLS_COMPILE_TIME,
      
      .runtime_revision  = ai_platform_runtime_get_revision(),
      .runtime_version   = ai_platform_runtime_get_version(),

      .tool_revision     = AI_TOOLS_REVISION_ID,
      .tool_version      = {AI_TOOLS_VERSION_MAJOR, AI_TOOLS_VERSION_MINOR,
                            AI_TOOLS_VERSION_MICRO, 0x0},
      .tool_api_version  = AI_STRUCT_INIT,

      .api_version            = ai_platform_api_get_version(),
      .interface_api_version  = ai_platform_interface_api_get_version(),
      
      .n_macc            = 212118,
      .n_inputs          = 0,
      .inputs            = NULL,
      .n_outputs         = 0,
      .outputs           = NULL,
      .params            = AI_STRUCT_INIT,
      .activations       = AI_STRUCT_INIT,
      .n_nodes           = 0,
      .signature         = 0xaa89cd0e,
    };

    if (!ai_platform_api_get_network_report(network, &r)) return false;

    *report = r;
    return true;
  }
  return false;
}



AI_API_ENTRY
ai_bool ai_network_get_report(
  ai_handle network, ai_network_report* report)
{
  ai_network* net_ctx = AI_NETWORK_ACQUIRE_CTX(network);

  if (report && net_ctx)
  {
    ai_network_report r = {
      .model_name        = AI_NETWORK_MODEL_NAME,
      .model_signature   = AI_NETWORK_MODEL_SIGNATURE,
      .model_datetime    = AI_TOOLS_DATE_TIME,
      
      .compile_datetime  = AI_TOOLS_COMPILE_TIME,
      
      .runtime_revision  = ai_platform_runtime_get_revision(),
      .runtime_version   = ai_platform_runtime_get_version(),

      .tool_revision     = AI_TOOLS_REVISION_ID,
      .tool_version      = {AI_TOOLS_VERSION_MAJOR, AI_TOOLS_VERSION_MINOR,
                            AI_TOOLS_VERSION_MICRO, 0x0},
      .tool_api_version  = AI_STRUCT_INIT,

      .api_version            = ai_platform_api_get_version(),
      .interface_api_version  = ai_platform_interface_api_get_version(),
      
      .n_macc            = 212118,
      .n_inputs          = 0,
      .inputs            = NULL,
      .n_outputs         = 0,
      .outputs           = NULL,
      .map_signature     = AI_MAGIC_SIGNATURE,
      .map_weights       = AI_STRUCT_INIT,
      .map_activations   = AI_STRUCT_INIT,
      .n_nodes           = 0,
      .signature         = 0xaa89cd0e,
    };

    if (!ai_platform_api_get_network_report(network, &r)) return false;

    *report = r;
    return true;
  }
  return false;
}


AI_API_ENTRY
ai_error ai_network_get_error(ai_handle network)
{
  return ai_platform_network_get_error(network);
}


AI_API_ENTRY
ai_error ai_network_create(
  ai_handle* network, const ai_buffer* network_config)
{
  return ai_platform_network_create(
    network, network_config, 
    AI_CONTEXT_OBJ(&AI_NET_OBJ_INSTANCE),
    AI_TOOLS_API_VERSION_MAJOR, AI_TOOLS_API_VERSION_MINOR, AI_TOOLS_API_VERSION_MICRO);
}


AI_API_ENTRY
ai_error ai_network_create_and_init(
  ai_handle* network, const ai_handle activations[], const ai_handle weights[])
{
  ai_error err;
  ai_network_params params;

  err = ai_network_create(network, AI_NETWORK_DATA_CONFIG);
  if (err.type != AI_ERROR_NONE) {
    return err;
  }
  
  if (ai_network_data_params_get(&params) != true) {
    err = ai_network_get_error(*network);
    return err;
  }
#if defined(AI_NETWORK_DATA_ACTIVATIONS_COUNT)
  /* set the addresses of the activations buffers */
  for (ai_u16 idx=0; activations && idx<params.map_activations.size; idx++) {
    AI_BUFFER_ARRAY_ITEM_SET_ADDRESS(&params.map_activations, idx, activations[idx]);
  }
#endif
#if defined(AI_NETWORK_DATA_WEIGHTS_COUNT)
  /* set the addresses of the weight buffers */
  for (ai_u16 idx=0; weights && idx<params.map_weights.size; idx++) {
    AI_BUFFER_ARRAY_ITEM_SET_ADDRESS(&params.map_weights, idx, weights[idx]);
  }
#endif
  if (ai_network_init(*network, &params) != true) {
    err = ai_network_get_error(*network);
  }
  return err;
}


AI_API_ENTRY
ai_buffer* ai_network_inputs_get(ai_handle network, ai_u16 *n_buffer)
{
  if (network == AI_HANDLE_NULL) {
    network = (ai_handle)&AI_NET_OBJ_INSTANCE;
    AI_NETWORK_OBJ(network)->magic = AI_MAGIC_CONTEXT_TOKEN;
  }
  return ai_platform_inputs_get(network, n_buffer);
}


AI_API_ENTRY
ai_buffer* ai_network_outputs_get(ai_handle network, ai_u16 *n_buffer)
{
  if (network == AI_HANDLE_NULL) {
    network = (ai_handle)&AI_NET_OBJ_INSTANCE;
    AI_NETWORK_OBJ(network)->magic = AI_MAGIC_CONTEXT_TOKEN;
  }
  return ai_platform_outputs_get(network, n_buffer);
}


AI_API_ENTRY
ai_handle ai_network_destroy(ai_handle network)
{
  return ai_platform_network_destroy(network);
}


AI_API_ENTRY
ai_bool ai_network_init(
  ai_handle network, const ai_network_params* params)
{
  ai_network* net_ctx = AI_NETWORK_OBJ(ai_platform_network_init(network, params));
  ai_bool ok = true;

  if (!net_ctx) return false;
  ok &= network_configure_weights(net_ctx, params);
  ok &= network_configure_activations(net_ctx, params);

  ok &= ai_platform_network_post_init(network);

  return ok;
}


AI_API_ENTRY
ai_i32 ai_network_run(
  ai_handle network, const ai_buffer* input, ai_buffer* output)
{
  return ai_platform_network_process(network, input, output);
}


AI_API_ENTRY
ai_i32 ai_network_forward(ai_handle network, const ai_buffer* input)
{
  return ai_platform_network_process(network, input, NULL);
}



#undef AI_NETWORK_MODEL_SIGNATURE
#undef AI_NET_OBJ_INSTANCE
#undef AI_TOOLS_DATE_TIME
#undef AI_TOOLS_COMPILE_TIME

