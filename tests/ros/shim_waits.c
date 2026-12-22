/* Waits 0.3 s on one primitive with an absolute wall-clock deadline and prints how long that
 * took on the monotonic clock. Everything it waits for stays taken. */
#define _GNU_SOURCE
#include <linux/futex.h>
#include <pthread.h>
#include <semaphore.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/syscall.h>
#include <sys/timerfd.h>
#include <time.h>
#include <unistd.h>

static pthread_mutex_t mutex = PTHREAD_MUTEX_INITIALIZER, taken = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t cond = PTHREAD_COND_INITIALIZER;
static pthread_rwlock_t rwlock = PTHREAD_RWLOCK_INITIALIZER;

static void *hold(void *arg)
{
  pthread_mutex_lock(&taken);
  pthread_rwlock_wrlock(&rwlock);
  sem_post(arg);
  pause();
  return NULL;
}

static double now(clockid_t id)
{
  struct timespec ts;
  clock_gettime(id, &ts);
  return ts.tv_sec + ts.tv_nsec / 1e9;
}

int main(int argc, char **argv)
{
  (void)argc;
  const char *what = argv[1];
  sem_t ready, empty;
  pthread_t thread;
  int word = 0;
  sem_init(&ready, 0, 0);
  sem_init(&empty, 0, 0);
  pthread_create(&thread, NULL, hold, &ready);
  sem_wait(&ready);
  pthread_mutex_lock(&mutex);
  puts("ready");
  fflush(stdout);
  getchar();
  double start = now(CLOCK_MONOTONIC), end = now(CLOCK_REALTIME) + 0.3;
  struct timespec d = {(time_t)end, (long)((end - (time_t)end) * 1e9)};
#define IS(name) (!strcmp(what, name))
  if (IS("cond_timedwait")) {
    while (pthread_cond_timedwait(&cond, &mutex, &d) == 0) {}
  } else if (IS("cond_clockwait")) {
    while (pthread_cond_clockwait(&cond, &mutex, CLOCK_REALTIME, &d) == 0) {}
  } else if (IS("mutex_timedlock")) {
    pthread_mutex_timedlock(&taken, &d);
  } else if (IS("mutex_clocklock")) {
    pthread_mutex_clocklock(&taken, CLOCK_REALTIME, &d);
  } else if (IS("rwlock_timedrdlock")) {
    pthread_rwlock_timedrdlock(&rwlock, &d);
  } else if (IS("rwlock_timedwrlock")) {
    pthread_rwlock_timedwrlock(&rwlock, &d);
  } else if (IS("rwlock_clockrdlock")) {
    pthread_rwlock_clockrdlock(&rwlock, CLOCK_REALTIME, &d);
  } else if (IS("rwlock_clockwrlock")) {
    pthread_rwlock_clockwrlock(&rwlock, CLOCK_REALTIME, &d);
  } else if (IS("sem_timedwait")) {
    sem_timedwait(&empty, &d);
  } else if (IS("sem_clockwait")) {
    sem_clockwait(&empty, CLOCK_REALTIME, &d);
  } else if (IS("clock_nanosleep")) {
    clock_nanosleep(CLOCK_REALTIME, TIMER_ABSTIME, &d, NULL);
  } else if (IS("futex")) {
    syscall(
      SYS_futex, &word, FUTEX_WAIT_BITSET | FUTEX_PRIVATE_FLAG | FUTEX_CLOCK_REALTIME, 0, &d, NULL,
      FUTEX_BITSET_MATCH_ANY);
  } else if (IS("timerfd")) {
    struct itimerspec t = {{0, 0}, d};
    timerfd_settime(timerfd_create(CLOCK_REALTIME, 0), TFD_TIMER_ABSTIME, &t, NULL);
  } else {
    return 2;
  }
  printf("%f\n", now(CLOCK_MONOTONIC) - start);
  fflush(stdout);
  _exit(0);
}
