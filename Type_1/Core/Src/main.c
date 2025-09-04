#include "stm32f4xx_hal.h"
#include "weights.h"
#include <stdint.h>
#include <string.h>
#include <stdio.h>

// Model configuration
#define SEQ_LEN 1
#define VOCAB_SIZE 32
#define EMBED_DIM 16
#define NUM_HEADS 2
#define HEAD_DIM (EMBED_DIM / NUM_HEADS)
#define FF_DIM 32
#define MAX_WORD_LEN 10 // Maximum length of input word

// Fixed-point scaling factor
#define Q15_SCALE (1 << 15)
#define Q15_TO_INT(x) ((x) / Q15_SCALE)
#define INT_TO_Q15(x) ((x) * Q15_SCALE)

// Vocabulary (32 words)
static const char *vocab[VOCAB_SIZE] = {
    "the", "cat", "dog", "is", "on", "mat", "and", "run",
    "sit", "hat", "sun", "fun", "big", "small", "house", "mouse",
    "day", "night", "play", "say", "see", "tree", "car", "far",
    "red", "blue", "green", "yellow", "black", "white", "jump", "stop"
};

// Static buffers
static int16_t embedding[SEQ_LEN][EMBED_DIM];
static int16_t query[SEQ_LEN][EMBED_DIM];
static int16_t key[SEQ_LEN][EMBED_DIM];
static int16_t value[SEQ_LEN][EMBED_DIM];
static int16_t attention[SEQ_LEN][SEQ_LEN];
static int16_t output[SEQ_LEN][EMBED_DIM];
static int16_t ff_output[SEQ_LEN][FF_DIM];
static int16_t final_output[SEQ_LEN][EMBED_DIM];
static int16_t logits[VOCAB_SIZE];

// UART handle
UART_HandleTypeDef huart1;

// Matrix multiplication (Q15 fixed-point)
void matmul_q15(const int16_t *A, const int16_t *B, int16_t *C, int m, int n, int p) {
    for (int i = 0; i < m; i++) {
        for (int j = 0; j < p; j++) {
            int32_t sum = 0;
            for (int k = 0; k < n; k++) {
                sum += (int32_t)A[i * n + k] * B[k * p + j];
            }
            C[i * p + j] = (int16_t)(sum >> 15);
        }
    }
}

// Softmax (simplified, scaled to Q15)
void softmax_q15(int16_t *input, int len) {
    int16_t max_val = input[0];
    for (int i = 1; i < len; i++) {
        if (input[i] > max_val) max_val = input[i];
    }
    int32_t sum = 0;
    for (int i = 0; i < len; i++) {
        input[i] = input[i] - max_val; // Prevent overflow
        sum += INT_TO_Q15(1); // Approximate exp
    }
    for (int i = 0; i < len; i++) {
        input[i] = (int16_t)(((int32_t)input[i] * Q15_SCALE) / sum);
    }
}

// Transformer forward pass
int transformer_next_word(uint8_t input_token) {
    // Embedding
    for (int j = 0; j < EMBED_DIM; j++) {
        embedding[0][j] = embed_weights[input_token][j];
    }

    // Multi-head attention (simplified for single token)
    matmul_q15((int16_t *)embedding, (int16_t *)query_weights, (int16_t *)query, SEQ_LEN, EMBED_DIM, EMBED_DIM);
    matmul_q15((int16_t *)embedding, (int16_t *)key_weights, (int16_t *)key, SEQ_LEN, EMBED_DIM, EMBED_DIM);
    matmul_q15((int16_t *)embedding, (int16_t *)value_weights, (int16_t *)value, SEQ_LEN, EMBED_DIM, EMBED_DIM);

    // Attention scores (single token, trivial attention)
    attention[0][0] = INT_TO_Q15(1); // Single token attends to itself

    // Attention output
    matmul_q15((int16_t *)attention, (int16_t *)value, (int16_t *)output, SEQ_LEN, SEQ_LEN, EMBED_DIM);

    // Feed-forward
    matmul_q15((int16_t *)output, (int16_t *)ff_weights1, (int16_t *)ff_output, SEQ_LEN, EMBED_DIM, FF_DIM);
    for (int j = 0; j < FF_DIM; j++) {
        ff_output[0][j] = ff_output[0][j] > 0 ? ff_output[0][j] : 0; // ReLU
    }
    matmul_q15((int16_t *)ff_output, (int16_t *)ff_weights2, (int16_t *)final_output, SEQ_LEN, FF_DIM, EMBED_DIM);

    // Output logits
    matmul_q15((int16_t *)final_output, (int16_t *)output_weights, (int16_t *)logits, SEQ_LEN, EMBED_DIM, VOCAB_SIZE);

    // Find max logit (argmax)
    int max_idx = 0;
    int16_t max_val = logits[0];
    for (int i = 1; i < VOCAB_SIZE; i++) {
        if (logits[i] > max_val) {
            max_val = logits[i];
            max_idx = i;
        }
    }

    return max_idx; // Predicted next word token
}

// Find token for a given word
int find_token(const char *word) {
    for (int i = 0; i < VOCAB_SIZE; i++) {
        if (strcmp(word, vocab[i]) == 0) {
            return i;
        }
    }
    return -1; // Invalid word
}

// System initialization functions
void SystemClock_Config(void);
static void MX_GPIO_Init(void);
static void MX_USART1_UART_Init(void);
void Error_Handler(void);

int main(void)
{
    // Initialize HAL
    HAL_Init();

    // Configure system clock
    SystemClock_Config();

    // Initialize peripherals
    MX_GPIO_Init();
    MX_USART1_UART_Init();

    // Main loop for interactive input/output
    while (1)
    {
        // Prompt user for input
        char prompt[] = "Enter word: \r\n";
        HAL_UART_Transmit(&huart1, (uint8_t *)prompt, strlen(prompt), HAL_MAX_DELAY);

        // Receive input word from PuTTY
        char rx_buffer[MAX_WORD_LEN + 2]; // +2 for \r\n
        uint8_t rx_char;
        int rx_index = 0;

        // Read until newline or buffer full
        while (rx_index < MAX_WORD_LEN) {
            HAL_UART_Receive(&huart1, &rx_char, 1, HAL_MAX_DELAY);
            if (rx_char == '\r' || rx_char == '\n') {
                rx_buffer[rx_index] = '\0'; // Null-terminate
                break;
            }
            rx_buffer[rx_index++] = rx_char;
        }
        rx_buffer[rx_index] = '\0'; // Ensure null-terminated

        // Find token for input word
        int input_token = find_token(rx_buffer);
        if (input_token == -1) {
            char error[] = "Error: Invalid word. Try again (e.g., 'the', 'cat').\r\n\r\n";
            HAL_UART_Transmit(&huart1, (uint8_t *)error, strlen(error), HAL_MAX_DELAY);
            continue;
        }

        // Predict next word
        int predicted_token = transformer_next_word((uint8_t)input_token);

        // Output result via UART
        char msg[50];
        sprintf(msg, "Input word: %s, Predicted next word: %s\r\n\r\n", vocab[input_token], vocab[predicted_token]);
        HAL_UART_Transmit(&huart1, (uint8_t *)msg, strlen(msg), HAL_MAX_DELAY);
    }
}

void SystemClock_Config(void)
{
    RCC_OscInitTypeDef RCC_OscInitStruct = {0};
    RCC_ClkInitTypeDef RCC_ClkInitStruct = {0};

    __HAL_RCC_PWR_CLK_ENABLE();
    __HAL_PWR_VOLTAGESCALING_CONFIG(PWR_REGULATOR_VOLTAGE_SCALE1);

    RCC_OscInitStruct.OscillatorType = RCC_OSCILLATORTYPE_HSI;
    RCC_OscInitStruct.HSIState = RCC_HSI_ON;
    RCC_OscInitStruct.HSICalibrationValue = RCC_HSICALIBRATION_DEFAULT;
    RCC_OscInitStruct.PLL.PLLState = RCC_PLL_ON;
    RCC_OscInitStruct.PLL.PLLSource = RCC_PLLSOURCE_HSI;
    RCC_OscInitStruct.PLL.PLLM = 8;
    RCC_OscInitStruct.PLL.PLLN = 180;
    RCC_OscInitStruct.PLL.PLLP = RCC_PLLP_DIV2;
    RCC_OscInitStruct.PLL.PLLQ = 7;
    if (HAL_RCC_OscConfig(&RCC_OscInitStruct) != HAL_OK)
    {
        Error_Handler();
    }

    RCC_ClkInitStruct.ClockType = RCC_CLOCKTYPE_HCLK|RCC_CLOCKTYPE_SYSCLK
                                |RCC_CLOCKTYPE_PCLK1|RCC_CLOCKTYPE_PCLK2;
    RCC_ClkInitStruct.SYSCLKSource = RCC_SYSCLKSOURCE_PLLCLK;
    RCC_ClkInitStruct.AHBCLKDivider = RCC_SYSCLK_DIV1;
    RCC_ClkInitStruct.APB1CLKDivider = RCC_HCLK_DIV4;
    RCC_ClkInitStruct.APB2CLKDivider = RCC_HCLK_DIV2;
    if (HAL_RCC_ClockConfig(&RCC_ClkInitStruct, FLASH_LATENCY_5) != HAL_OK)
    {
        Error_Handler();
    }
}

static void MX_USART1_UART_Init(void)
{
    huart1.Instance = USART1;
    huart1.Init.BaudRate = 115200;
    huart1.Init.WordLength = UART_WORDLENGTH_8B;
    huart1.Init.StopBits = UART_STOPBITS_1;
    huart1.Init.Parity = UART_PARITY_NONE;
    huart1.Init.Mode = UART_MODE_TX_RX;
    huart1.Init.HwFlowCtl = UART_HWCONTROL_NONE;
    huart1.Init.OverSampling = UART_OVERSAMPLING_16;
    if (HAL_UART_Init(&huart1) != HAL_OK)
    {
        Error_Handler();
    }
}

static void MX_GPIO_Init(void)
{
    GPIO_InitTypeDef GPIO_InitStruct = {0};

    // Enable GPIOA clock
    __HAL_RCC_GPIOA_CLK_ENABLE();

    // Configure PA9 (TX) and PA10 (RX) for USART1
    GPIO_InitStruct.Pin = GPIO_PIN_9 | GPIO_PIN_10;
    GPIO_InitStruct.Mode = GPIO_MODE_AF_PP;
    GPIO_InitStruct.Pull = GPIO_NOPULL;
    GPIO_InitStruct.Speed = GPIO_SPEED_FREQ_VERY_HIGH;
    GPIO_InitStruct.Alternate = GPIO_AF7_USART1;
    HAL_GPIO_Init(GPIOA, &GPIO_InitStruct);
}

void Error_Handler(void)
{
    __disable_irq();
    while (1)
    {
    }
}
