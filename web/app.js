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
  const hasPhoto = Boolean(sample || file);
  if (hasPhoto) $("preview").src = sample ? "/sample" : previewUrl;
  else $("preview").removeAttribute("src");
  $("preview").hidden = !hasPhoto;
  $("clear").hidden = !hasPhoto;
  $("drop-copy").hidden = hasPhoto;
  $("photo").value = "";
  clearPredictions();
  resetDish();
  message("scan-message", "");
  updateScanControls();
}

function resetDish() {
  // Ignore any lookup that's still running for the last dish.
  choosing++;
  dish = undefined;
  references = [];
  $("picked").hidden = true;
  $("change-dish").hidden = true;
  for (const choice of $("guesses").children) choice.setAttribute("aria-pressed", "false");
  $("portion-form").hidden = true;
  $("amount").value = "";
  $("dish-search").value = "";
  showMatches();
  message("portion-message", "");
}

function updateScanControls() {
  const busy = scanning || saving;
  for (const id of ["model", "photo", "sample", "upload", "clear"]) $(id).disabled = busy;
  for (const id of ["amount", "reference", "change-dish", "dish-search"]) $(id).disabled = saving;
  for (const size of $("sizes").children) size.disabled = saving;
  $("scan").disabled = busy || !(photo || samplePhoto);
  $("scan").textContent = scanning ? "Looking at your photo…" : "Find dish";
}

function clearPredictions() {
  $("guesses").replaceChildren();
  $("explanation").hidden = true;
  $("explanation").open = false;
  $("target").replaceChildren();
  $("target").onchange = null;
  $("crop").removeAttribute("src");
  $("overlay").removeAttribute("src");
}

function showExplanation(crop, guesses) {
  $("crop").src = crop;
  $("target").replaceChildren(...guesses.map(guess =>
    new Option(guess.name + " · " + (guess.score * 100).toFixed(1) + "%", guess.dish)));
  function compare() {
    const guess = guesses[$("target").selectedIndex];
    $("overlay").src = guess.overlay || crop;
    $("overlay").alt = "Grad-CAM for " + guess.name;
    $("cam-note").textContent = guess.overlay
      ? "Orange and red show stronger support for " + guess.name +
        ". Each map has its own scale. Comparing maps won’t change your meal."
      : "No positive region stood out for " + guess.name + ". Both images show the input.";
  }
  $("target").onchange = compare;
  compare();
  $("explanation").hidden = false;
}

async function scan() {
  if (scanning || saving || !(photo || samplePhoto)) return;
  scanning = true;
  updateScanControls();
  clearPredictions();
  message("scan-message", "Looking at the photo…");
  const form = new FormData();
  form.append("explain", "true");
  form.append("model", $("model").value);
  if (samplePhoto) form.append("sample", "true");
  else form.append("photo", photo);

  try {
    const {crop, guesses} = await api("/api/scan", {method: "POST", body: form});
    showExplanation(crop, guesses);
    $("guesses").replaceChildren(...guesses.map(guess => {
      const choice = button(guess.name, () => {
        if (saving) return;
        $("target").value = guess.dish;
        $("target").onchange();
        selectDish(guess.dish, guess.name);
      }, "guess");
      const score = document.createElement("span");
      score.textContent = (guess.score * 100).toFixed(1) + "%";
      choice.append(score);
      choice.dataset.dish = guess.dish;
      choice.setAttribute("aria-pressed", String(dish === guess.dish));
      return choice;
    }));
    message("scan-message", "Check the suggestions or search by name.");
    if (!dish && window.matchMedia("(max-width: 730px)").matches) $("portion").scrollIntoView();
  } catch (error) {
    message("scan-message", error.message, true);
  } finally {
    scanning = false;
    updateScanControls();
  }
}

function showQuickPicks() {
  for (const id of ["hummus", "falafel", "baklava"]) {
    const item = searchDishes.find(entry => entry.id === id);
    if (!item) continue;
    const pick = button(item.name, () => selectDish(id, item.name));
    const image = new Image();
    image.alt = "";
    image.onerror = () => image.remove();
    image.src = "/menu/" + id;
    pick.prepend(image);
    $("menu").append(pick);
  }
}

function showMatches() {
  const query = $("dish-search").value.trim().toLocaleLowerCase();
  $("matches").replaceChildren();
  $("matches").hidden = !query;
  $("quick").hidden = Boolean(query || dish || !$("menu").childElementCount);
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
  $("quick").hidden = true;
  $("picked").textContent = name;
  $("picked").hidden = false;
  $("change-dish").hidden = false;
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
    showSizes();
  } catch (error) {
    if (selection === choosing) message("portion-message", error.message, true);
  }
}

function showSizes() {
  const reference = references[$("reference").selectedIndex];
  const grams = reference.unit === "grams";
  const sizes = grams ? [50, 100, 150, 200] : [0.5, 1, 1.5, 2];
  // A number in grams makes little sense after switching to servings.
  $("amount").value = "";
  $("sizes").replaceChildren(...sizes.map(size => button(size + (grams ? " g" : "×"), () => {
    $("amount").value = size;
    updateEstimate();
  }, "plain")));
  updateEstimate();
}

const nutrientNames = ["protein", "carbs", "fat", "fiber"];
const grams = new Intl.NumberFormat(undefined, {maximumFractionDigits: 1});

function showNutrients(container, meals) {
  container.replaceChildren();
  if (!meals.length) return;
  for (const key of nutrientNames) {
    const values = meals.map(meal => meal[key]).filter(Number.isFinite);
    const item = document.createElement("div");
    item.textContent = key[0].toUpperCase() + key.slice(1);
    const amount = document.createElement("strong");
    const total = values.reduce((sum, value) => sum + value, 0);
    amount.textContent = values.length ? grams.format(total) + " g" : "Unknown";
    item.append(amount);
    if (values.length && values.length < meals.length) {
      const coverage = document.createElement("small");
      coverage.textContent = values.length + " of " + meals.length + " meals";
      item.append(coverage);
    }
    container.append(item);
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
  const nutrients = {};
  for (const [key, rate] of Object.entries(reference.nutrients)) nutrients[key] = rate * amount;
  showNutrients($("meal-nutrients"), valid ? [nutrients] : []);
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
  const breakdown = document.createElement("span");
  breakdown.textContent = nutrientNames.map(key => {
    const value = meal.nutrients[key];
    return key + " " + (Number.isFinite(value) ? grams.format(value) + " g" : "unknown");
  }).join(" · ");
  details.append(breakdown);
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
  $("day-nutrients").replaceChildren();
  if (!day) {
    message("journal-message", "Choose a date to view your meals.");
    return;
  }
  message("journal-message", "Loading meals…");
  try {
    const meals = await api("/api/meals?day=" + encodeURIComponent(day));
    if (selection !== loadingDay) return;
    $("entries").replaceChildren(...meals.map(meal => journalEntry(meal, day)));
    showNutrients($("day-nutrients"), meals.map(meal => meal.nutrients));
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
$("upload").addEventListener("click", () => $("photo").click());
$("photo").addEventListener("change", () => $("tracker").scrollIntoView());
$("clear").addEventListener("click", () => showPhoto(null));
$("sample").addEventListener("click", () => {
  showPhoto(null, true);
  $("tracker").scrollIntoView();
  scan();
});
$("model").addEventListener("change", () => {
  clearPredictions();
  message("scan-message", photo || samplePhoto ? "Find the dish again with this model." : "");
});
$("scan").addEventListener("click", scan);
$("change-dish").addEventListener("click", resetDish);
$("dish-search").addEventListener("input", showMatches);
$("reference").addEventListener("change", showSizes);
$("amount").addEventListener("input", updateEstimate);
$("portion-form").addEventListener("submit", save);
$("day").value = today();
$("day").addEventListener("change", () => loadJournal());
$("today").addEventListener("click", () => {
  $("day").value = today();
  loadJournal();
});
api("/api/dishes").then(dishes => {
    searchDishes = dishes;
    showQuickPicks();
    showMatches();
  })
  .catch(error => message("portion-message", error.message, true));
loadJournal();
