#include <stdio.h>
#include <stdlib.h>
#include <sys/utsname.h>
#include <time.h>

#if defined(REQUIRE_QNX) && (!defined(__QNX__) || __QNX__ < 800)
#error This target requires the QNX SDP 8.0 compiler.
#endif

#if defined(__QNX__)
#include <errno.h>
#include <stdint.h>
#include <sys/neutrino.h>

static int check_receive_timeout(void)
{
    int channel = ChannelCreate(_NTO_CHF_PRIVATE);
    if (channel == -1) {
        perror("ChannelCreate");
        return -1;
    }

    struct _pulse message;
    const uint64_t timeout_ns = 100000000; /* 100 ms */
    if (TimerTimeout(CLOCK_MONOTONIC, _NTO_TIMEOUT_RECEIVE, NULL, &timeout_ns,
                     NULL) == -1) {
        perror("TimerTimeout");
        if (ChannelDestroy(channel) == -1) {
            perror("ChannelDestroy");
        }
        return -1;
    }

    /* The next kernel call consumes the receive timeout. */
    rcvid_t received = MsgReceive(channel, &message, sizeof(message), NULL);
    int receive_error = received == -1 ? errno : 0;
    int destroy_result = ChannelDestroy(channel);
    if (destroy_result == -1) {
        perror("ChannelDestroy");
    }

    if (receive_error != ETIMEDOUT) {
        if (received == -1) {
            errno = receive_error;
            perror("MsgReceive");
        } else {
            fputs("Unexpected message or pulse on the private channel\n", stderr);
        }
        return -1;
    }

    return destroy_result;
}
#endif

int main(void)
{
    struct utsname system;
    struct timespec now;

    if (uname(&system) == -1) {
        perror("uname");
        return EXIT_FAILURE;
    }
    if (clock_gettime(CLOCK_MONOTONIC, &now) == -1) {
        perror("clock_gettime");
        return EXIT_FAILURE;
    }

    printf("system=%s release=%s machine=%s\n", system.sysname, system.release,
           system.machine);

#if defined(__QNX__)
    if (check_receive_timeout() != 0) {
        return EXIT_FAILURE;
    }
    puts("QNX SMOKE PASS: private-channel receive returned ETIMEDOUT");
#else
    puts("HOST SMOKE PASS: uname and CLOCK_MONOTONIC available");
#endif

    return EXIT_SUCCESS;
}
