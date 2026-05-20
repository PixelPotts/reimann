/*
 * Segmented Sieve of Eratosthenes - generates prime gaps as binary uint16.
 * Sieves up to a configurable limit (default 10 billion) for ~450M gaps.
 * Usage: ./generate_gaps [limit] [output_file]
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <math.h>
#include <time.h>

#define SEGMENT_SIZE (1 << 20)  /* 1M per segment */
#define BUF_SIZE (1 << 20)      /* 1M write buffer */

int main(int argc, char *argv[]) {
    uint64_t limit = 5000000000ULL;  /* default: 5 billion */
    const char *outfile = "prime_gaps.bin";

    if (argc > 1) limit = strtoull(argv[1], NULL, 10);
    if (argc > 2) outfile = argv[2];

    printf("Generating prime gaps up to %llu...\n", (unsigned long long)limit);

    /* Step 1: small primes via simple sieve up to sqrt(limit) */
    uint64_t sqrt_limit = (uint64_t)sqrt((double)limit) + 1;
    uint8_t *is_composite_small = calloc(sqrt_limit + 1, 1);
    if (!is_composite_small) { perror("calloc"); return 1; }

    uint64_t small_prime_cap = 1000000;
    uint64_t *small_primes = malloc(small_prime_cap * sizeof(uint64_t));
    uint64_t num_small = 0;

    for (uint64_t i = 2; i <= sqrt_limit; i++) {
        if (!is_composite_small[i]) {
            if (num_small >= small_prime_cap) {
                small_prime_cap *= 2;
                small_primes = realloc(small_primes, small_prime_cap * sizeof(uint64_t));
            }
            small_primes[num_small++] = i;
            if (i <= (uint64_t)sqrt((double)sqrt_limit)) {
                for (uint64_t j = i * i; j <= sqrt_limit; j += i)
                    is_composite_small[j] = 1;
            }
        }
    }
    free(is_composite_small);

    printf("Found %llu small primes up to %llu\n",
           (unsigned long long)num_small, (unsigned long long)sqrt_limit);

    /* Step 2: segmented sieve */
    FILE *fp = fopen(outfile, "wb");
    if (!fp) { perror("fopen"); return 1; }

    uint8_t *sieve = malloc(SEGMENT_SIZE);
    uint16_t *buf = malloc(BUF_SIZE * sizeof(uint16_t));
    uint64_t buf_pos = 0;
    uint64_t prev_prime = 0;
    uint64_t gap_count = 0;
    uint64_t max_gap = 0;
    uint16_t max_gap_16 = 0;

    time_t start = time(NULL);
    time_t last_report = start;

    for (uint64_t low = 0; low < limit; low += SEGMENT_SIZE) {
        uint64_t high = low + SEGMENT_SIZE - 1;
        if (high >= limit) high = limit;

        memset(sieve, 0, SEGMENT_SIZE);

        for (uint64_t i = 0; i < num_small; i++) {
            uint64_t p = small_primes[i];
            uint64_t start_j = (low / p) * p;
            if (start_j < low) start_j += p;
            if (start_j == p) start_j += p;  /* don't mark p itself */
            for (uint64_t j = start_j; j <= high; j += p)
                sieve[j - low] = 1;
        }

        uint64_t seg_start = (low < 2) ? 2 : low;
        for (uint64_t i = seg_start; i <= high; i++) {
            if (!sieve[i - low]) {
                if (prev_prime > 0) {
                    uint64_t gap = i - prev_prime;
                    if (gap > max_gap) max_gap = gap;
                    uint16_t g16 = (gap > 65535) ? 65535 : (uint16_t)gap;
                    if (g16 > max_gap_16) max_gap_16 = g16;
                    buf[buf_pos++] = g16;
                    gap_count++;

                    if (buf_pos >= BUF_SIZE) {
                        fwrite(buf, sizeof(uint16_t), buf_pos, fp);
                        buf_pos = 0;
                    }
                }
                prev_prime = i;
            }
        }

        time_t now = time(NULL);
        if (now - last_report >= 5) {
            double pct = 100.0 * (double)(high + 1) / (double)limit;
            double elapsed = difftime(now, start);
            printf("  %.1f%% done (%llu gaps so far, %.0fs elapsed)\n",
                   pct, (unsigned long long)gap_count, elapsed);
            last_report = now;
        }
    }

    /* flush remaining */
    if (buf_pos > 0)
        fwrite(buf, sizeof(uint16_t), buf_pos, fp);

    fclose(fp);

    double elapsed = difftime(time(NULL), start);
    uint64_t file_size = gap_count * sizeof(uint16_t);

    printf("\nDone in %.0fs!\n", elapsed);
    printf("Total gaps: %llu\n", (unsigned long long)gap_count);
    printf("Max gap: %llu (stored as %u)\n",
           (unsigned long long)max_gap, max_gap_16);
    printf("File: %s (%llu MB)\n", outfile,
           (unsigned long long)(file_size / (1024 * 1024)));

    free(sieve);
    free(buf);
    free(small_primes);
    return 0;
}
