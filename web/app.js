const $ = id => document.getElementById(id);
const number = new Intl.NumberFormat();
let photo;
let previewUrl;
let samplePhoto = false;
let scanning = false;
let dish;
let references = [];
let searchDishes = [];
let choosing = 0;
let loadingDay = 0;
let saving = false;

function message(id, text, error = false) {
  $(id).textContent = text;
  $(id).classList.toggle("error", error);
}

async function api(path, options) {
  const response = await fetch(path, options);
  if (!response.headers.get("content-type")?.includes("application/json")) {
    throw new Error("The tracker couldn't complete that request.");
  }
  const data = await response.json();
  if (!response.ok) throw new Error(data.error);
  return data;
}

function send(method, data) {
  return {method, headers: {"Content-Type": "application/json"}, body: JSON.stringify(data)};
}

function button(label, onClick, className = "") {
  const item = document.createElement("button");
  item.type = "button";
  item.className = className;
  item.textContent = label;
  item.addEventListener("click", onClick);
  return item;
}

function showPhoto(file, sample = false) {
  if (scanning || saving) return;
  if (previewUrl) URL.revokeObjectURL(previewUrl);
  photo = file;
  samplePhoto = sample;
  previewUrl = file ? URL.createObjectURL(file) : null;
  $("preview").src = sample ? "/sample" : previewUrl;
  $("preview").hidden = false;
  $("drop-copy").hidden = true;
  $("guesses").replaceChildren();
  // A new photo needs its own dish and portion, even if the old lookup is still running.
  choosing++;
  dish = undefined;
  references = [];
  $("picked").hidden = true;
  $("portion-form").hidden = true;
  $("amount").value = "";
  $("dish-search").value = "";
  showMatches();
  message("portion-message", "");
  message("scan-message", "");
  updateScanControls();
}

function updateScanControls() {
  const busy = scanning || saving;
  for (const id of ["model", "photo", "sample"]) $(id).disabled = busy;
  $("scan").disabled = busy || !(photo || samplePhoto);
}

async function scan() {
  if (scanning || saving || !(photo || samplePhoto)) return;
  scanning = true;
  updateScanControls();
  $("guesses").replaceChildren();
  message("scan-message", "Looking at the photo…");
  const form = new FormData();
  form.append("model", $("model").value);
  if (samplePhoto) form.append("sample", "true");
  else form.append("photo", photo);

  try {
    const guesses = await api("/api/scan", {method: "POST", body: form});
    $("guesses").replaceChildren(...guesses.map(guess => {
      const choice = button(
        guess.name + " · " + (guess.score * 100).toFixed(1) + "%",
        () => selectDish(guess.dish, guess.name), "guess",
      );
      choice.dataset.dish = guess.dish;
      choice.setAttribute("aria-pressed", String(dish === guess.dish));
      return choice;
    }));
    message("scan-message", "Pick a guess or search for the dish by name.");
  } catch (error) {
    message("scan-message", error.message, true);
  } finally {
    scanning = false;
    updateScanControls();
  }
}

function showMatches() {
  const query = $("dish-search").value.trim().toLocaleLowerCase();
  $("matches").replaceChildren();
  $("matches").hidden = !query;
  if (!query) return;
  const matches = searchDishes.filter(item =>
    (item.name + " " + item.aliases).toLocaleLowerCase().includes(query));
  for (const item of matches.slice(0, 8)) {
    $("matches").append(button(item.name, () => selectDish(item.id, item.name), "guess"));
  }
  if (!matches.length) $("matches").textContent = "No matching dish in the nutrition table.";
}

async function selectDish(id, name) {
  if (saving) return;
  const selection = ++choosing;
  dish = id;
  $("picked").textContent = name;
  $("picked").hidden = false;
  $("matches").hidden = true;
  $("dish-search").value = "";
  $("portion-form").hidden = true;
  $("amount").value = "";
  message("portion-message", "Loading nutrition references…");
  for (const choice of $("guesses").children) {
    choice.setAttribute("aria-pressed", String(choice.dataset.dish === dish));
  }
  try {
    const options = await api("/api/references/" + encodeURIComponent(id));
    if (selection !== choosing) return;
    references = options;
    if (!references.length) {
      message("portion-message", "The local table has no calorie reference for this dish.");
      return;
    }
    $("reference").replaceChildren(...references.map(item => new Option(item.name, item.id)));
    $("portion-form").hidden = false;
    message("portion-message", "");
    updateEstimate();
  } catch (error) {
    if (selection === choosing) message("portion-message", error.message, true);
  }
}

function updateEstimate() {
  const reference = references[$("reference").selectedIndex];
  if (!reference) return;
  const amount = $("amount").valueAsNumber;
  const value = amount * reference.rate;
  const floor = Math.floor(value);
  const calories = value - floor === 0.5 ? floor + floor % 2 : Math.round(value);
  const valid = Number.isFinite(value) && amount > 0;
  $("unit").textContent = reference.unit === "servings" && reference.serving
    ? "Servings (" + reference.serving + ")" : "Portion in " + reference.unit;
  $("energy").textContent = valid ? number.format(calories) + " kcal" : "—";
  $("source").hidden = !reference.url;
  if (reference.url) $("source").href = reference.url;
  $("source").title = reference.source;
  $("save").disabled = !valid || saving;
}

async function save(event) {
  event.preventDefault();
  if (saving) return;
  saving = true;
  updateScanControls();
  updateEstimate();
  try {
    await api("/api/meals", send("POST", {
      dish, reference: Number($("reference").value), amount: $("amount").valueAsNumber,
    }));
    $("amount").value = "";
    message("portion-message", "Meal saved to today’s journal.");
    $("day").value = today();
    await loadJournal();
  } catch (error) {
    message("portion-message", error.message, true);
  } finally {
    saving = false;
    updateScanControls();
    updateEstimate();
  }
}

function today() {
  const date = new Date();
  return [date.getFullYear(), date.getMonth() + 1, date.getDate()]
    .map(part => String(part).padStart(2, "0")).join("-");
}

function journalEntry(meal, day) {
  const entry = document.createElement("div");
  entry.className = "entry";
  const details = document.createElement("div");
  const name = document.createElement("strong");
  name.textContent = meal.name;
  const summary = document.createElement("span");
  summary.textContent = meal.saved_at.slice(11, 16) + " · " + meal.portion + " " + meal.unit
    + " · " + number.format(meal.calories) + " kcal";
  details.append(name, summary);
  const edit = button("Edit portion", () => {
    const form = document.createElement("form");
    const label = document.createElement("label");
    label.textContent = "Portion in " + meal.unit;
    const amount = document.createElement("input");
    Object.assign(amount, {type: "number", value: meal.portion, min: "0.01", step: "any", required: true});
    label.append(amount);
    const submit = document.createElement("button");
    submit.textContent = "Update";
    form.append(label, submit, button("Cancel", () => form.replaceWith(edit), "plain"));
    form.addEventListener("submit", async event => {
      event.preventDefault();
      if (submit.disabled) return;
      submit.disabled = true;
      try {
        await api("/api/meals/" + meal.meal_id + "?day=" + encodeURIComponent(day),
          send("PATCH", {amount: amount.valueAsNumber, previous_amount: meal.portion}));
        if ($("day").value === day) await loadJournal("Portion updated.");
      } catch (error) {
        if ($("day").value === day) message("journal-message", error.message, true);
        submit.disabled = false;
      }
    });
    edit.replaceWith(form);
    amount.focus();
  }, "plain");
  entry.append(details, edit);
  return entry;
}

async function loadJournal(successMessage = "") {
  const selection = ++loadingDay;
  const day = $("day").value;
  // Clear the old entries so they can't be edited while another date loads.
  $("entries").replaceChildren();
  $("total").textContent = "—";
  if (!day) {
    message("journal-message", "Choose a date to view your meals.");
    return;
  }
  message("journal-message", "Loading meals…");
  try {
    const meals = await api("/api/meals?day=" + encodeURIComponent(day));
    if (selection !== loadingDay) return;
    $("entries").replaceChildren(...meals.map(meal => journalEntry(meal, day)));
    $("total").textContent = number.format(meals.reduce((sum, meal) => sum + meal.calories, 0)) + " kcal";
    message("journal-message", meals.length ? successMessage : "No meals saved for this date.");
  } catch (error) {
    if (selection === loadingDay) message("journal-message", error.message, true);
  }
}

function hideMissingSample() {
  $("hero-image").hidden = true;
  $("sample").hidden = true;
}

$("hero-image").addEventListener("error", hideMissingSample);
if ($("hero-image").complete && !$("hero-image").naturalWidth) hideMissingSample();
$("photo").addEventListener("change", event => {
  if (event.target.files[0]) showPhoto(event.target.files[0]);
});
$("drop").addEventListener("dragover", event => {
  event.preventDefault();
  if (!scanning && !saving) $("drop").classList.add("dragging");
});
$("drop").addEventListener("dragleave", () => $("drop").classList.remove("dragging"));
$("drop").addEventListener("drop", event => {
  event.preventDefault();
  $("drop").classList.remove("dragging");
  if (!scanning && event.dataTransfer.files[0]) showPhoto(event.dataTransfer.files[0]);
});
$("sample").addEventListener("click", () => { showPhoto(null, true); scan(); });
$("scan").addEventListener("click", scan);
$("dish-search").addEventListener("input", showMatches);
$("reference").addEventListener("change", updateEstimate);
$("amount").addEventListener("input", updateEstimate);
$("portion-form").addEventListener("submit", save);
$("day").value = today();
$("day").addEventListener("change", () => loadJournal());
api("/api/dishes").then(dishes => { searchDishes = dishes; showMatches(); })
  .catch(error => message("portion-message", error.message, true));
loadJournal();
